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

array<Point2f, 4> orderCorners(const array<Point2f, 4>& pts)
{
    Point2f center(0, 0);
    for (const auto& p : pts) center += p;
    center *= 0.25f;

    array<Point2f, 4> sorted = pts;
    sort(sorted.begin(), sorted.end(), [&](const Point2f& a, const Point2f& b) {
        return atan2(a.y - center.y, a.x - center.x) < atan2(b.y - center.y, b.x - center.x);
    });

    // 选上方且偏水平的边当顶边，保证摆正后文字方向顺着原图
    int topEdge = 0;
    double bestScore = 1e18;
    for (int i = 0; i < 4; ++i) {
        Point2f a = sorted[i];
        Point2f b = sorted[(i + 1) % 4];
        Point2f mid = 0.5f * (a + b);
        double dy = fabs(b.y - a.y);
        double dx = fabs(b.x - a.x);
        double score = mid.y + (dy > dx * 1.15 ? 1e5 : 0.0);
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

bool isValidQuad(const array<Point2f, 4>& q, const Size& sz)
{
    vector<Point2f> poly(q.begin(), q.end());
    if (!isContourConvex(poly)) return false;

    double area = fabs(contourArea(poly));
    double imgArea = static_cast<double>(sz.width) * sz.height;
    if (area < imgArea * 0.08 || area > imgArea * 0.96) return false;

    double lens[4];
    for (int i = 0; i < 4; ++i) {
        Point2f v1 = q[(i + 3) % 4] - q[i];
        Point2f v2 = q[(i + 1) % 4] - q[i];
        double l1 = norm(v1), l2 = norm(v2);
        if (l1 < 20.0 || l2 < 20.0) return false;
        lens[i] = l2;
        double cosAng = clamp((v1.x * v2.x + v1.y * v2.y) / (l1 * l2), -1.0, 1.0);
        double deg = acos(cosAng) * 180.0 / kPi;
        if (deg < 45.0 || deg > 135.0) return false;
    }

    double r1 = max(lens[0], lens[2]) / max(1.0, min(lens[0], lens[2]));
    double r2 = max(lens[1], lens[3]) / max(1.0, min(lens[1], lens[3]));
    if (r1 > 2.2 || r2 > 2.2) return false;

    return true;
}

bool approxToQuad(const vector<Point>& contour, array<Point2f, 4>& quad)
{
    vector<Point> hull;
    convexHull(contour, hull);
    double peri = arcLength(hull, true);
    if (peri < 80.0) return false;

    for (double eps = 0.015; eps <= 0.09; eps += 0.005) {
        vector<Point> approx;
        approxPolyDP(hull, approx, eps * peri, true);
        if (approx.size() == 4) {
            for (int i = 0; i < 4; ++i) {
                quad[i] = Point2f(static_cast<float>(approx[i].x), static_cast<float>(approx[i].y));
            }
            quad = orderCorners(quad);
            return true;
        }
    }
    return false;
}

Mat buildMultiChannelEdges(const Mat& bgr)
{
    Mat smooth;
    bilateralFilter(bgr, smooth, 9, 50, 50);

    Mat lab;
    cvtColor(smooth, lab, COLOR_BGR2Lab);
    vector<Mat> ch;
    split(lab, ch);

    // Lab 三通道分别提边缘再合并，木纹和白纸在色度通道上边界更干净
    Mat edgeUnion = Mat::zeros(bgr.size(), CV_8U);
    for (int i = 0; i < 3; ++i) {
        Mat blurred, e;
        GaussianBlur(ch[i], blurred, Size(5, 5), 1.0);
        Scalar meanVal, stdVal;
        meanStdDev(blurred, meanVal, stdVal);
        double hi = clamp(stdVal[0] * 1.4, 25.0, 120.0);
        double lo = hi * 0.45;
        Canny(blurred, e, lo, hi, 3, true);
        bitwise_or(edgeUnion, e, edgeUnion);
    }
    return edgeUnion;
}

// 沿着图四周采背景 Lab 颜色，压低亮度权重以抗桌面阴影
Mat segmentByBorderColor(const Mat& bgr)
{
    Mat smooth, lab;
    GaussianBlur(bgr, smooth, Size(7, 7), 0);
    cvtColor(smooth, lab, COLOR_BGR2Lab);

    int b = max(8, min(bgr.cols, bgr.rows) / 25);
    vector<Vec3b> samples;
    samples.reserve((bgr.cols + bgr.rows) * b);

    auto collect = [&](const Rect& r) {
        Mat sub = lab(r);
        for (int y = 0; y < sub.rows; ++y) {
            const Vec3b* row = sub.ptr<Vec3b>(y);
            for (int x = 0; x < sub.cols; ++x) samples.push_back(row[x]);
        }
    };
    collect(Rect(0, 0, bgr.cols, b));
    collect(Rect(0, bgr.rows - b, bgr.cols, b));
    collect(Rect(0, b, b, bgr.rows - 2 * b));
    collect(Rect(bgr.cols - b, b, b, bgr.rows - 2 * b));

    vector<uchar> ls, as, bs;
    ls.reserve(samples.size());
    as.reserve(samples.size());
    bs.reserve(samples.size());
    for (const auto& s : samples) {
        ls.push_back(s[0]);
        as.push_back(s[1]);
        bs.push_back(s[2]);
    }
    auto med = [](vector<uchar>& v) {
        size_t m = v.size() / 2;
        nth_element(v.begin(), v.begin() + m, v.end());
        return static_cast<double>(v[m]);
    };
    double bgL = med(ls), bgA = med(as), bgB = med(bs);

    Mat distF(bgr.size(), CV_32F);
    for (int y = 0; y < lab.rows; ++y) {
        const Vec3b* row = lab.ptr<Vec3b>(y);
        float* drow = distF.ptr<float>(y);
        for (int x = 0; x < lab.cols; ++x) {
            double dL = row[x][0] - bgL;
            double dA = row[x][1] - bgA;
            double dB = row[x][2] - bgB;
            drow[x] = static_cast<float>(sqrt(0.35 * dL * dL + dA * dA + dB * dB));
        }
    }

    Mat dist8, mask;
    normalize(distF, dist8, 0, 255, NORM_MINMAX, CV_8U);
    threshold(dist8, mask, 0, 255, THRESH_BINARY | THRESH_OTSU);

    int kClose = max(9, (min(bgr.cols, bgr.rows) / 40) | 1);
    morphologyEx(mask, mask, MORPH_CLOSE, getStructuringElement(MORPH_RECT, Size(kClose, kClose)));
    morphologyEx(mask, mask, MORPH_OPEN, getStructuringElement(MORPH_RECT, Size(5, 5)));
    return mask;
}

double edgeSupportScore(const array<Point2f, 4>& q, const Mat& edges)
{
    Mat dil;
    dilate(edges, dil, getStructuringElement(MORPH_RECT, Size(5, 5)));

    int hit = 0, total = 0;
    for (int i = 0; i < 4; ++i) {
        Point2f a = q[i], b = q[(i + 1) % 4];
        int steps = max(20, static_cast<int>(norm(b - a) / 2.0));
        for (int s = 1; s < steps; ++s) {
            float t = static_cast<float>(s) / steps;
            int x = cvRound(a.x + (b.x - a.x) * t);
            int y = cvRound(a.y + (b.y - a.y) * t);
            if (x >= 0 && x < dil.cols && y >= 0 && y < dil.rows) {
                ++total;
                if (dil.at<uchar>(y, x) > 0) ++hit;
            }
        }
    }
    return total > 0 ? static_cast<double>(hit) / total : 0.0;
}

array<Point2f, 4> refineQuadWithEdges(const array<Point2f, 4>& initQuad, const Mat& edges)
{
    vector<Point> edgePts;
    findNonZero(edges, edgePts);

    array<Vec4f, 4> lines;
    for (int i = 0; i < 4; ++i) {
        Point2f a = initQuad[i];
        Point2f b = initQuad[(i + 1) % 4];
        Point2f ab = b - a;
        double len = hypot(ab.x, ab.y);
        if (len < 20.0) return initQuad;

        Point2f u(static_cast<float>(ab.x / len), static_cast<float>(ab.y / len));
        Point2f n(-u.y, u.x);
        double band = max(4.0, len * 0.025);

        vector<Point2f> inliers;
        for (const auto& pt : edgePts) {
            Point2f d(pt.x - a.x, pt.y - a.y);
            double proj = d.x * u.x + d.y * u.y;
            double dist = fabs(d.x * n.x + d.y * n.y);
            if (proj > len * 0.12 && proj < len * 0.88 && dist <= band) {
                inliers.emplace_back(static_cast<float>(pt.x), static_cast<float>(pt.y));
            }
        }

        if (inliers.size() < 15) {
            lines[i] = Vec4f(u.x, u.y, a.x, a.y);
        } else {
            fitLine(inliers, lines[i], DIST_HUBER, 0, 0.01, 0.01);
        }
    }

    array<Point2f, 4> out;
    for (int i = 0; i < 4; ++i) {
        if (!intersectLines(lines[(i + 3) % 4], lines[i], out[i])) return initQuad;
        if (norm(out[i] - initQuad[i]) > max(edges.cols, edges.rows) * 0.08) return initQuad;
    }
    return orderCorners(out);
}

bool detectBookQuad(const Mat& work, Mat& edgesOut, array<Point2f, 4>& bestQuad)
{
    edgesOut = buildMultiChannelEdges(work);
    vector<array<Point2f, 4>> candidates;

    // 路径1：多通道边缘闭运算后提轮廓
    Mat closedEdges;
    morphologyEx(edgesOut, closedEdges, MORPH_CLOSE, getStructuringElement(MORPH_RECT, Size(7, 7)));
    vector<vector<Point>> c1;
    findContours(closedEdges, c1, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
    sort(c1.begin(), c1.end(), [](const auto& a, const auto& b) {
        return contourArea(a) > contourArea(b);
    });
    for (size_t i = 0; i < std::min<size_t>(c1.size(), 5); ++i) {
        array<Point2f, 4> q;
        if (approxToQuad(c1[i], q) && isValidQuad(q, work.size())) {
            candidates.push_back(q);
        }
    }

    // 路径2：四周背景色差分割后提轮廓
    Mat bgMask = segmentByBorderColor(work);
    vector<vector<Point>> c2;
    findContours(bgMask, c2, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
    sort(c2.begin(), c2.end(), [](const auto& a, const auto& b) {
        return contourArea(a) > contourArea(b);
    });
    for (size_t i = 0; i < std::min<size_t>(c2.size(), 5); ++i) {
        array<Point2f, 4> q;
        if (approxToQuad(c2[i], q) && isValidQuad(q, work.size())) {
            candidates.push_back(q);
        }
    }

    if (candidates.empty()) return false;

    double bestScore = -1.0;
    double imgArea = static_cast<double>(work.cols) * work.rows;
    for (const auto& q : candidates) {
        vector<Point2f> poly(q.begin(), q.end());
        double areaRatio = fabs(contourArea(poly)) / imgArea;
        double support = edgeSupportScore(q, edgesOut);
        double score = support * 0.7 + areaRatio * 0.3;
        if (score > bestScore) {
            bestScore = score;
            bestQuad = q;
        }
    }

    bestQuad = refineQuadWithEdges(bestQuad, edgesOut);
    return isValidQuad(bestQuad, work.size());
}

} // namespace

int main(int argc, char** argv)
{
    SetConsoleOutputCP(CP_UTF8);
    utils::logging::setLogLevel(utils::logging::LOG_LEVEL_SILENT);

    string path = "D:/homework/Machine Vision/class2_test3/image.jpg";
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

    double scale = 1.0;
    int maxSide = max(src.cols, src.rows);
    if (maxSide > 900) {
        scale = 800.0 / maxSide;
    }

    Mat work;
    if (scale < 0.99) {
        resize(src, work, Size(), scale, scale, INTER_AREA);
    } else {
        work = src.clone();
    }

    Mat edges;
    array<Point2f, 4> workQuad;
    if (!detectBookQuad(work, edges, workQuad)) {
        cout << "未检测到有效书本四边形轮廓" << endl;
        return -1;
    }

    array<Point2f, 4> quad;
    for (int i = 0; i < 4; ++i) {
        quad[i] = Point2f(static_cast<float>(workQuad[i].x / scale),
                          static_cast<float>(workQuad[i].y / scale));
    }

    double wTop = norm(quad[1] - quad[0]);
    double wBot = norm(quad[2] - quad[3]);
    double hLeft = norm(quad[3] - quad[0]);
    double hRight = norm(quad[2] - quad[1]);
    int outW = max(1, cvRound(max(wTop, wBot)));
    int outH = max(1, cvRound(max(hLeft, hRight)));

    array<Point2f, 4> dstPts = {
        Point2f(0.0f, 0.0f),
        Point2f(static_cast<float>(outW - 1), 0.0f),
        Point2f(static_cast<float>(outW - 1), static_cast<float>(outH - 1)),
        Point2f(0.0f, static_cast<float>(outH - 1))
    };

    Mat H = getPerspectiveTransform(quad.data(), dstPts.data());
    Mat rectified;
    warpPerspective(src, rectified, H, Size(outW, outH), INTER_CUBIC);

    Mat vis = src.clone();
    for (int i = 0; i < 4; ++i) {
        line(vis, quad[i], quad[(i + 1) % 4], Scalar(0, 255, 0), 2, LINE_AA);
        circle(vis, quad[i], 6, Scalar(0, 0, 255), -1, LINE_AA);
    }

    cout << fixed << setprecision(1);
    cout << "检测四个角点（顺时针，从左上开始）：" << endl;
    for (int i = 0; i < 4; ++i) {
        cout << "  [" << (i + 1) << "] (" << quad[i].x << ", " << quad[i].y << ")" << endl;
    }
    cout << "透视摆正输出尺寸：" << outW << " x " << outH << endl;

    std::error_code ec;
    std::filesystem::path outDir = std::filesystem::absolute(path).parent_path() / "output";
    std::filesystem::create_directories(outDir, ec);

    imwrite((outDir / "1_edges.png").string(), edges);
    imwrite((outDir / "2_detected.png").string(), vis);
    imwrite((outDir / "3_rectified.png").string(), rectified);
    cout << "结果已保存到：" << outDir.string() << endl;

    if (!noGui) {
        imshow("src", src);
        imshow("detected", vis);
        imshow("rectified", rectified);
        waitKey(0);
    }

    return 0;
}
