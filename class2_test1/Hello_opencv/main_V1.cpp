#include <opencv2/opencv.hpp>
#include <opencv2/core/utils/logger.hpp>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <algorithm>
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

struct PartMetrics {
    double length = 0.0;
    double width = 0.0;
    double contrast = 80.0;
    bool valid = false;
};

struct Segment {
    Point2d p1;
    Point2d p2;
    double angle = 0.0; // [0, pi)
    double length = 0.0;
    bool isParallel = true;
};

double angleDiffPi(double a, double b)
{
    double d = fabs(a - b);
    while (d >= kPi) d -= kPi;
    return min(d, kPi - d);
}

// 统一两条霍夫直线的法向方向后再算夹角和法向距离
void lineDiff(const Vec2f& a, const Vec2f& b, double& angDiff, double& rhoDiff)
{
    double r1 = a[0], t1 = a[1];
    double r2 = b[0], t2 = b[1];
    if (r1 < 0) { r1 = -r1; t1 += kPi; }
    if (r2 < 0) { r2 = -r2; t2 += kPi; }
    t1 = fmod(t1, 2.0 * kPi);
    t2 = fmod(t2, 2.0 * kPi);

    double d = fabs(t1 - t2);
    if (d > kPi) d = 2.0 * kPi - d;
    if (d > kPi * 0.5) {
        angDiff = kPi - d;
        rhoDiff = fabs(r1 + r2);
    } else {
        angDiff = d;
        rhoDiff = fabs(r1 - r2);
    }
}

PartMetrics estimatePart(const Mat& gray)
{
    PartMetrics m;
    Mat blur, bin;
    GaussianBlur(gray, blur, Size(3, 3), 0);
    threshold(blur, bin, 0, 255, THRESH_BINARY | THRESH_OTSU);

    // 顺手算前景和背景的灰度差，后面给 Canny 定阈值用
    Scalar meanFg = mean(blur, bin);
    Scalar meanBg = mean(blur, 255 - bin);
    m.contrast = fabs(meanFg[0] - meanBg[0]);

    vector<vector<Point>> contours;
    findContours(bin, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
    if (contours.empty()) {
        m.length = max(gray.cols, gray.rows) * 0.8;
        m.width = min(gray.cols, gray.rows) * 0.4;
        return m;
    }

    size_t bestIdx = 0;
    double bestArea = 0.0;
    for (size_t i = 0; i < contours.size(); ++i) {
        double area = contourArea(contours[i]);
        if (area > bestArea) {
            bestArea = area;
            bestIdx = i;
        }
    }

    RotatedRect box = minAreaRect(contours[bestIdx]);
    m.length = max(box.size.width, box.size.height);
    m.width = min(box.size.width, box.size.height);
    m.valid = (m.length > 10.0 && m.width > 5.0);
    if (!m.valid) {
        m.length = max(gray.cols, gray.rows) * 0.8;
        m.width = min(gray.cols, gray.rows) * 0.4;
    }
    return m;
}

Mat extractEdges(const Mat& workGray, double contrast)
{
    // 边缘贴图边时容易断，先补一圈边再做滤波和 Canny
    const int pad = 16;
    Mat padded, blur, edgesPadded;
    copyMakeBorder(workGray, padded, pad, pad, pad, pad, BORDER_REPLICATE);
    GaussianBlur(padded, blur, Size(5, 5), 1.0);

    double highThresh = clamp(contrast * 1.05, 35.0, 200.0);
    double lowThresh = highThresh * 0.45;
    Canny(blur, edgesPadded, lowThresh, highThresh, 3, true);

    return edgesPadded(Rect(pad, pad, workGray.cols, workGray.rows)).clone();
}

vector<Vec2f> detectTwoLongLines(const Mat& edges, double partLen, double partWidth)
{
    const double maxAngDiff = 8.0 * kPi / 180.0;
    const double minDist = partWidth * 0.55;
    const double maxDist = partWidth * 1.25;

    int thresh = max(30, static_cast<int>(partLen * 0.42));
    int minThresh = max(20, static_cast<int>(partLen * 0.16));

    vector<Vec2f> bestPair;
    while (thresh >= minThresh) {
        vector<Vec2f> raw;
        HoughLines(edges, raw, 1.0, kPi / 180.0, thresh);
        if (raw.size() >= 2) {
            // 先去重，保留靠前的代表直线
            vector<Vec2f> uniq;
            for (const auto& l : raw) {
                bool dup = false;
                for (const auto& u : uniq) {
                    double ad = 0.0, rd = 0.0;
                    lineDiff(l, u, ad, rd);
                    if (ad < maxAngDiff && rd < partWidth * 0.15) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) uniq.push_back(l);
                if (uniq.size() >= 20) break;
            }

            // 两条长边平行且间距接近零件宽度，这样能把内孔边自然排除掉
            for (size_t i = 0; i < uniq.size(); ++i) {
                for (size_t j = i + 1; j < uniq.size(); ++j) {
                    double ad = 0.0, rd = 0.0;
                    lineDiff(uniq[i], uniq[j], ad, rd);
                    if (ad < maxAngDiff && rd >= minDist && rd <= maxDist) {
                        bestPair = { uniq[i], uniq[j] };
                        return bestPair;
                    }
                }
            }
        }
        thresh = static_cast<int>(thresh * 0.85);
    }

    // 兜底：放宽间距下限再找一对平行线
    vector<Vec2f> raw;
    HoughLines(edges, raw, 1.0, kPi / 180.0, minThresh);
    if (!raw.empty()) {
        bestPair.push_back(raw[0]);
        for (size_t i = 1; i < raw.size(); ++i) {
            double ad = 0.0, rd = 0.0;
            lineDiff(raw[0], raw[i], ad, rd);
            if (ad < 12.0 * kPi / 180.0 && rd >= partWidth * 0.35) {
                bestPair.push_back(raw[i]);
                break;
            }
        }
    }
    return bestPair;
}

void drawInfiniteLine(Mat& img, const Vec2f& lineParam, const Scalar& color, int thickness)
{
    double rho = lineParam[0];
    double theta = lineParam[1];
    double a = cos(theta), b = sin(theta);
    double x0 = a * rho, y0 = b * rho;
    double span = hypot(img.cols, img.rows) * 1.5;

    Point pt1(cvRound(x0 + span * (-b)), cvRound(y0 + span * a));
    Point pt2(cvRound(x0 - span * (-b)), cvRound(y0 - span * a));
    line(img, pt1, pt2, color, thickness, LINE_AA);
}

Segment makeSegment(const Point2d& p1, const Point2d& p2, bool isParallel)
{
    Segment s;
    s.p1 = p1;
    s.p2 = p2;
    s.length = hypot(p2.x - p1.x, p2.y - p1.y);
    double ang = atan2(p2.y - p1.y, p2.x - p1.x);
    if (ang < 0) ang += kPi;
    if (ang >= kPi) ang -= kPi;
    s.angle = ang;
    s.isParallel = isParallel;
    return s;
}

// 用带状区域内的真实边缘点重新拟合，修掉 HoughLinesP 的轻微偏移
Segment refineSegment(const Segment& seg, const vector<Point>& edgePts, double bandHalf, double maxGap)
{
    Point2d u(cos(seg.angle), sin(seg.angle));
    Point2d n(-u.y, u.x);
    Point2d mid = 0.5 * (seg.p1 + seg.p2);

    double t1 = (seg.p1 - mid).dot(u);
    double t2 = (seg.p2 - mid).dot(u);
    double tMin = min(t1, t2) - maxGap * 0.6;
    double tMax = max(t1, t2) + maxGap * 0.6;

    vector<Point2f> inliers;
    for (const auto& pt : edgePts) {
        Point2d d(pt.x - mid.x, pt.y - mid.y);
        if (fabs(d.dot(n)) <= bandHalf) {
            double t = d.dot(u);
            if (t >= tMin && t <= tMax) {
                inliers.emplace_back(static_cast<float>(pt.x), static_cast<float>(pt.y));
            }
        }
    }

    if (inliers.size() < 8) return seg;

    Vec4f fitted;
    fitLine(inliers, fitted, DIST_L2, 0, 0.01, 0.01);
    Point2d fu(fitted[0], fitted[1]);
    Point2d f0(fitted[2], fitted[3]);

    vector<double> proj;
    proj.reserve(inliers.size());
    for (const auto& pt : inliers) {
        proj.push_back((pt.x - f0.x) * fu.x + (pt.y - f0.y) * fu.y);
    }
    sort(proj.begin(), proj.end());

    // 找最大连续段，防止把远处无关边缘也拉进来
    size_t bestStart = 0, bestEnd = 0;
    size_t curStart = 0;
    for (size_t i = 1; i < proj.size(); ++i) {
        if (proj[i] - proj[i - 1] > maxGap) {
            if (proj[i - 1] - proj[curStart] > proj[bestEnd] - proj[bestStart]) {
                bestStart = curStart;
                bestEnd = i - 1;
            }
            curStart = i;
        }
    }
    if (proj.back() - proj[curStart] > proj[bestEnd] - proj[bestStart]) {
        bestStart = curStart;
        bestEnd = proj.size() - 1;
    }

    Point2d q1 = f0 + fu * proj[bestStart];
    Point2d q2 = f0 + fu * proj[bestEnd];
    return makeSegment(q1, q2, seg.isParallel);
}

vector<Segment> detectFiveSegments(const Mat& edges, double mainNormalTheta, double partLen, double partWidth)
{
    double mainDir = fmod(mainNormalTheta + kPi * 0.5, kPi);
    double perpDir = fmod(mainNormalTheta, kPi);
    if (mainDir < 0) mainDir += kPi;
    if (perpDir < 0) perpDir += kPi;

    int pThresh = max(12, static_cast<int>(partLen * 0.08));
    double minLen = partLen * 0.12;
    double maxGap = partLen * 0.05;

    vector<Vec4i> raw;
    HoughLinesP(edges, raw, 1.0, kPi / 180.0, pThresh, minLen, maxGap);

    const double dirTol = 10.0 * kPi / 180.0;
    vector<Segment> filtered;
    for (const auto& s : raw) {
        Point2d p1(s[0], s[1]), p2(s[2], s[3]);
        double ang = atan2(p2.y - p1.y, p2.x - p1.x);
        if (ang < 0) ang += kPi;
        if (ang >= kPi) ang -= kPi;

        bool isPar = angleDiffPi(ang, mainDir) < dirTol;
        bool isPerp = angleDiffPi(ang, perpDir) < dirTol;
        if (!isPar && !isPerp) continue;

        filtered.push_back(makeSegment(p1, p2, isPar));
    }

    sort(filtered.begin(), filtered.end(), [](const Segment& a, const Segment& b) {
        return a.length > b.length;
    });

    // 共线且挨得近的碎线段拼成一条
    const double mergeDist = max(4.0, partWidth * 0.06);
    const double mergeGap = partLen * 0.14;
    const double mergeAng = 8.0 * kPi / 180.0;

    vector<bool> used(filtered.size(), false);
    vector<Segment> merged;

    for (size_t i = 0; i < filtered.size(); ++i) {
        if (used[i]) continue;
        used[i] = true;

        const Segment& base = filtered[i];
        Point2d u(cos(base.angle), sin(base.angle));
        Point2d n(-u.y, u.x);
        Point2d origin = base.p1;

        double tMin = min(0.0, (base.p2 - origin).dot(u));
        double tMax = max(0.0, (base.p2 - origin).dot(u));

        bool changed = true;
        while (changed) {
            changed = false;
            for (size_t j = i + 1; j < filtered.size(); ++j) {
                if (used[j] || filtered[j].isParallel != base.isParallel) continue;
                if (angleDiffPi(filtered[j].angle, base.angle) > mergeAng) continue;

                double d1 = fabs((filtered[j].p1 - origin).dot(n));
                double d2 = fabs((filtered[j].p2 - origin).dot(n));
                if (max(d1, d2) > mergeDist) continue;

                double s1 = (filtered[j].p1 - origin).dot(u);
                double s2 = (filtered[j].p2 - origin).dot(u);
                double sMin = min(s1, s2), sMax = max(s1, s2);

                if (sMax >= tMin - mergeGap && sMin <= tMax + mergeGap) {
                    tMin = min(tMin, sMin);
                    tMax = max(tMax, sMax);
                    used[j] = true;
                    changed = true;
                }
            }
        }

        merged.push_back(makeSegment(origin + u * tMin, origin + u * tMax, base.isParallel));
    }

    vector<Point> edgePts;
    findNonZero(edges, edgePts);

    vector<Segment> refined;
    double bandHalf = max(3.0, partWidth * 0.035);
    double refineGap = max(6.0, partLen * 0.045);
    for (const auto& s : merged) {
        Segment r = refineSegment(s, edgePts, bandHalf, refineGap);
        if (r.length >= partLen * 0.14) {
            refined.push_back(r);
        }
    }

    // 精修后再按共线去一次重，避免同一条边留两条
    sort(refined.begin(), refined.end(), [](const Segment& a, const Segment& b) {
        return a.length > b.length;
    });

    vector<Segment> finalSegs;
    for (const auto& s : refined) {
        bool dup = false;
        Point2d mid = 0.5 * (s.p1 + s.p2);
        for (const auto& kept : finalSegs) {
            if (kept.isParallel != s.isParallel) continue;
            if (angleDiffPi(kept.angle, s.angle) > mergeAng) continue;
            Point2d u(cos(kept.angle), sin(kept.angle));
            Point2d n(-u.y, u.x);
            double dist = fabs((mid - kept.p1).dot(n));
            if (dist < max(5.0, partWidth * 0.07)) {
                dup = true;
                break;
            }
        }
        if (!dup) finalSegs.push_back(s);
        if (finalSegs.size() == 5) break;
    }

    return finalSegs;
}

} // namespace

int main(int argc, char** argv)
{
    SetConsoleOutputCP(CP_UTF8);
    utils::logging::setLogLevel(utils::logging::LOG_LEVEL_SILENT);

    string path = "D:/homework/Machine Vision/class2_test1/image.png";
    bool noGui = false;
    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        if (arg == "--no-gui") {
            noGui = true;
        } else {
            path = arg;
        }
    }

    Mat src = imread(path, IMREAD_COLOR);
    if (src.empty()) {
        cout << "打不开图片：" << path << endl;
        return -1;
    }

    Mat gray;
    cvtColor(src, gray, COLOR_BGR2GRAY);
    cout << "输入图像：" << path << " (" << src.cols << " x " << src.rows << ")" << endl;

    PartMetrics metrics = estimatePart(gray);

    // 图像太小的话霍夫角度误差大，先放大到统一尺度处理
    double scale = 1.0;
    if (metrics.length < 320.0) {
        scale = min(6.0, 360.0 / max(1.0, metrics.length));
    }

    Mat workSrc, workGray;
    if (scale > 1.01) {
        resize(src, workSrc, Size(), scale, scale, INTER_CUBIC);
        resize(gray, workGray, Size(), scale, scale, INTER_CUBIC);
    } else {
        workSrc = src.clone();
        workGray = gray.clone();
    }

    double workLen = metrics.length * scale;
    double workWidth = metrics.width * scale;
    int lineThick = max(1, cvRound(workLen / 200.0));
    const Scalar kYellow(0, 255, 255);

    Mat edges = extractEdges(workGray, metrics.contrast);

    vector<Vec2f> longLines = detectTwoLongLines(edges, workLen, workWidth);
    Mat longLineImg = workSrc.clone();
    for (const auto& l : longLines) {
        drawInfiniteLine(longLineImg, l, kYellow, lineThick);
    }

    double mainNormalTheta = longLines.empty() ? 0.0 : longLines[0][1];
    vector<Segment> fiveSegs = detectFiveSegments(edges, mainNormalTheta, workLen, workWidth);
    Mat fiveLineImg = workSrc.clone();
    for (const auto& s : fiveSegs) {
        line(fiveLineImg, Point(cvRound(s.p1.x), cvRound(s.p1.y)),
             Point(cvRound(s.p2.x), cvRound(s.p2.y)), kYellow, lineThick, LINE_AA);
    }

    cout << "检测到长边直线：" << longLines.size() << " 条" << endl;
    cout << "检测到直线轮廓：" << fiveSegs.size() << " 条" << endl;
    for (size_t i = 0; i < fiveSegs.size(); ++i) {
        const auto& s = fiveSegs[i];
        cout << "  [" << (i + 1) << "] ("
             << fixed << setprecision(1)
             << s.p1.x / scale << ", " << s.p1.y / scale << ") -> ("
             << s.p2.x / scale << ", " << s.p2.y / scale << "), len="
             << s.length / scale << endl;
    }

    std::error_code ec;
    std::filesystem::path outDir = std::filesystem::absolute(path).parent_path() / "output";
    std::filesystem::create_directories(outDir, ec);

    auto save = [&](const string& name, const Mat& img) {
        auto f = outDir / name;
        if (imwrite(f.string(), img)) {
            cout << "已保存：" << f.string() << endl;
        } else {
            cout << "保存失败：" << f.string() << endl;
        }
    };

    save("1_canny.png", edges);
    save("2_long_lines.png", longLineImg);
    save("3_five_lines.png", fiveLineImg);

    if (!noGui) {
        imshow("canny", edges);
        imshow("long_lines", longLineImg);
        imshow("five_lines", fiveLineImg);
        waitKey(0);
    }

    return 0;
}
