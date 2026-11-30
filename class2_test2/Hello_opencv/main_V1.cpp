#include <opencv2/opencv.hpp>
#include <opencv2/core/utils/logger.hpp>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <system_error>
#include <vector>

using namespace cv;
using namespace std;

namespace {

constexpr double kPi = 3.14159265358979323846;

// 往里缩一点再采四角颜色，避开截图可能自带的黑边框
Vec3b estimateCornerBg(const Mat& bgr, int margin)
{
    int patch = max(4, min(bgr.cols, bgr.rows) / 60);
    vector<Rect> rois = {
        Rect(margin, margin, patch, patch),
        Rect(bgr.cols - margin - patch, margin, patch, patch),
        Rect(margin, bgr.rows - margin - patch, patch, patch),
        Rect(bgr.cols - margin - patch, bgr.rows - margin - patch, patch, patch)
    };

    vector<uchar> bs, gs, rs;
    for (const auto& r : rois) {
        Rect valid = r & Rect(0, 0, bgr.cols, bgr.rows);
        if (valid.empty()) continue;
        Mat sub = bgr(valid);
        for (int y = 0; y < sub.rows; ++y) {
            const Vec3b* row = sub.ptr<Vec3b>(y);
            for (int x = 0; x < sub.cols; ++x) {
                bs.push_back(row[x][0]);
                gs.push_back(row[x][1]);
                rs.push_back(row[x][2]);
            }
        }
    }
    if (bs.empty()) return Vec3b(255, 255, 255);

    auto med = [](vector<uchar>& v) {
        size_t mid = v.size() / 2;
        nth_element(v.begin(), v.begin() + mid, v.end());
        return v[mid];
    };
    return Vec3b(med(bs), med(gs), med(rs));
}

bool intersectLines(const Vec4f& l1, const Vec4f& l2, Point2f& out)
{
    double vx1 = l1[0], vy1 = l1[1], x1 = l1[2], y1 = l1[3];
    double vx2 = l2[0], vy2 = l2[1], x2 = l2[2], y2 = l2[3];
    double det = vx1 * vy2 - vy1 * vx2;
    if (fabs(det) < 1e-6) return false;
    double t = ((x2 - x1) * vy2 - (y2 - y1) * vx2) / det;
    out = Point2f(static_cast<float>(x1 + t * vx1), static_cast<float>(y1 + t * vy1));
    return true;
}

// 排成左上、右上、右下、左下，同时保证只做最小角度旋转不把图转倒
array<Point2f, 4> orderCorners(const array<Point2f, 4>& pts)
{
    Point2f center(0, 0);
    for (const auto& p : pts) center += p;
    center *= 0.25f;

    array<Point2f, 4> sorted = pts;
    sort(sorted.begin(), sorted.end(), [&](const Point2f& a, const Point2f& b) {
        return atan2(a.y - center.y, a.x - center.x) < atan2(b.y - center.y, b.x - center.x);
    });

    // 找哪一条边最接近水平顶部（中点 y 最小且边大致偏水平）
    int topEdge = 0;
    double bestScore = 1e18;
    for (int i = 0; i < 4; ++i) {
        Point2f a = sorted[i];
        Point2f b = sorted[(i + 1) % 4];
        Point2f mid = 0.5f * (a + b);
        double dy = fabs(b.y - a.y);
        double dx = fabs(b.x - a.x);
        double score = mid.y + (dy > dx ? 1e5 : 0.0);
        if (score < bestScore) {
            bestScore = score;
            topEdge = i;
        }
    }

    array<Point2f, 4> out;
    for (int i = 0; i < 4; ++i) {
        out[i] = sorted[(topEdge + i) % 4];
    }
    return out;
}

// 用每条边附近的轮廓点做直线拟合再求交点，比纯 minAreaRect 更贴边
array<Point2f, 4> refineCorners(const array<Point2f, 4>& initPts, const vector<Point>& contour)
{
    array<Vec4f, 4> lines;
    bool allOk = true;

    for (int i = 0; i < 4; ++i) {
        Point2f a = initPts[i];
        Point2f b = initPts[(i + 1) % 4];
        Point2f ab = b - a;
        double len = hypot(ab.x, ab.y);
        if (len < 20.0) { allOk = false; break; }

        Point2f u(static_cast<float>(ab.x / len), static_cast<float>(ab.y / len));
        Point2f n(-u.y, u.x);
        double band = max(3.0, len * 0.015);

        vector<Point2f> edgePts;
        for (const auto& pt : contour) {
            Point2f d(pt.x - a.x, pt.y - a.y);
            double proj = d.x * u.x + d.y * u.y;
            double dist = fabs(d.x * n.x + d.y * n.y);
            if (proj > len * 0.08 && proj < len * 0.92 && dist <= band) {
                edgePts.emplace_back(static_cast<float>(pt.x), static_cast<float>(pt.y));
            }
        }

        if (edgePts.size() < 10) {
            lines[i] = Vec4f(u.x, u.y, a.x, a.y);
        } else {
            fitLine(edgePts, lines[i], DIST_HUBER, 0, 0.01, 0.01);
        }
    }

    if (!allOk) return initPts;

    array<Point2f, 4> refined;
    for (int i = 0; i < 4; ++i) {
        if (!intersectLines(lines[(i + 3) % 4], lines[i], refined[i])) {
            return initPts;
        }
    }
    return orderCorners(refined);
}

bool detectImageQuad(const Mat& src, array<Point2f, 4>& quad)
{
    int margin = max(4, min(src.cols, src.rows) / 100);
    Vec3b bg = estimateCornerBg(src, margin);

    Mat diff(src.size(), CV_8U);
    for (int y = 0; y < src.rows; ++y) {
        const Vec3b* srow = src.ptr<Vec3b>(y);
        uchar* drow = diff.ptr<uchar>(y);
        for (int x = 0; x < src.cols; ++x) {
            int db = abs(int(srow[x][0]) - int(bg[0]));
            int dg = abs(int(srow[x][1]) - int(bg[1]));
            int dr = abs(int(srow[x][2]) - int(bg[2]));
            drow[x] = static_cast<uchar>(max({ db, dg, dr }));
        }
    }

    Mat mask;
    threshold(diff, mask, 16, 255, THRESH_BINARY);

    // 清掉最外圈，防止截图黑框把整张图包成一个大轮廓
    mask.rowRange(0, margin).setTo(0);
    mask.rowRange(mask.rows - margin, mask.rows).setTo(0);
    mask.colRange(0, margin).setTo(0);
    mask.colRange(mask.cols - margin, mask.cols).setTo(0);

    int k = max(5, (min(src.cols, src.rows) / 80) | 1);
    Mat kernel = getStructuringElement(MORPH_RECT, Size(k, k));
    morphologyEx(mask, mask, MORPH_CLOSE, kernel);
    morphologyEx(mask, mask, MORPH_OPEN, getStructuringElement(MORPH_RECT, Size(3, 3)));

    vector<vector<Point>> contours;
    findContours(mask, contours, RETR_EXTERNAL, CHAIN_APPROX_NONE);
    if (contours.empty()) return false;

    size_t bestIdx = 0;
    double bestArea = 0.0;
    for (size_t i = 0; i < contours.size(); ++i) {
        double a = contourArea(contours[i]);
        if (a > bestArea) {
            bestArea = a;
            bestIdx = i;
        }
    }
    if (bestArea < src.cols * src.rows * 0.05) return false;

    vector<Point> hull;
    convexHull(contours[bestIdx], hull);
    RotatedRect box = minAreaRect(hull);

    Point2f rawPts[4];
    box.points(rawPts);
    array<Point2f, 4> ordered = orderCorners({ rawPts[0], rawPts[1], rawPts[2], rawPts[3] });
    quad = refineCorners(ordered, contours[bestIdx]);
    return true;
}

} // namespace

int main(int argc, char** argv)
{
    SetConsoleOutputCP(CP_UTF8);
    utils::logging::setLogLevel(utils::logging::LOG_LEVEL_SILENT);

    string path = "D:/homework/Machine Vision/class2_test2/image.png";
    bool noGui = false;
    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        if (arg == "--no-gui") noGui = true;
        else path = arg;
    }

    Mat src = imread(path, IMREAD_COLOR);
    if (src.empty()) {
        cout << "打不开图片：" << path << endl;
        return -1;
    }
    cout << "输入图像：" << path << " (" << src.cols << " x " << src.rows << ")" << endl;

    array<Point2f, 4> quad;
    if (!detectImageQuad(src, quad)) {
        cout << "未检测到有效主体边界" << endl;
        return -1;
    }

    double topAngle = atan2(quad[1].y - quad[0].y, quad[1].x - quad[0].x) * 180.0 / kPi;
    double wTop = norm(quad[1] - quad[0]);
    double wBot = norm(quad[2] - quad[3]);
    double hLeft = norm(quad[3] - quad[0]);
    double hRight = norm(quad[2] - quad[1]);
    int outW = max(1, cvRound(0.5 * (wTop + wBot)));
    int outH = max(1, cvRound(0.5 * (hLeft + hRight)));

    // 往里收 1.5 像素，去掉斜边抗锯齿留下的细白缝
    Point2f center(0, 0);
    for (const auto& p : quad) center += p;
    center *= 0.25f;

    array<Point2f, 4> srcPts = quad;
    for (auto& p : srcPts) {
        Point2f v = center - p;
        double d = hypot(v.x, v.y);
        if (d > 1.0) p += Point2f(static_cast<float>(v.x / d * 1.5), static_cast<float>(v.y / d * 1.5));
    }

    array<Point2f, 4> dstPts = {
        Point2f(0.0f, 0.0f),
        Point2f(static_cast<float>(outW - 1), 0.0f),
        Point2f(static_cast<float>(outW - 1), static_cast<float>(outH - 1)),
        Point2f(0.0f, static_cast<float>(outH - 1))
    };

    Mat H = getPerspectiveTransform(srcPts.data(), dstPts.data());
    Mat rectified;
    warpPerspective(src, rectified, H, Size(outW, outH), INTER_CUBIC, BORDER_REPLICATE);

    Mat vis = src.clone();
    for (int i = 0; i < 4; ++i) {
        line(vis, quad[i], quad[(i + 1) % 4], Scalar(0, 255, 0), 2, LINE_AA);
        circle(vis, quad[i], 5, Scalar(0, 0, 255), -1, LINE_AA);
    }

    cout << fixed << setprecision(2);
    cout << "检测倾斜角：" << topAngle << " 度，输出尺寸：" << outW << " x " << outH << endl;
    for (int i = 0; i < 4; ++i) {
        cout << "  角点 " << (i + 1) << ": (" << quad[i].x << ", " << quad[i].y << ")" << endl;
    }

    std::error_code ec;
    std::filesystem::path outDir = std::filesystem::absolute(path).parent_path() / "output";
    std::filesystem::create_directories(outDir, ec);

    imwrite((outDir / "1_detected.png").string(), vis);
    imwrite((outDir / "2_rectified.png").string(), rectified);
    cout << "结果已保存到：" << outDir.string() << endl;

    if (!noGui) {
        imshow("src", src);
        imshow("detected", vis);
        imshow("rectified", rectified);
        waitKey(0);
    }

    return 0;
}
