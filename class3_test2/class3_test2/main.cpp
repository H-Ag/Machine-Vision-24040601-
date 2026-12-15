#include <opencv2/opencv.hpp>
#include <opencv2/core/utils/logger.hpp>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <string>
#include <system_error>
#include <vector>

using namespace cv;
using namespace std;

namespace {

// BGR 三通道各自做直方图均衡再合回去
Mat equalizeHistBGR(const Mat& src)
{
    if (src.channels() == 1) {
        Mat dst;
        equalizeHist(src, dst);
        return dst;
    }

    vector<Mat> ch;
    split(src, ch);
    for (auto& c : ch) {
        equalizeHist(c, c);
    }
    Mat dst;
    merge(ch, dst);
    return dst;
}

// 转到 HSV 只均衡亮度 V 通道，颜色不容易跑偏
Mat equalizeHistHSV(const Mat& src)
{
    if (src.channels() == 1) {
        Mat dst;
        equalizeHist(src, dst);
        return dst;
    }

    Mat hsv;
    cvtColor(src, hsv, COLOR_BGR2HSV);
    vector<Mat> ch;
    split(hsv, ch);
    equalizeHist(ch[2], ch[2]);
    merge(ch, hsv);

    Mat dst;
    cvtColor(hsv, dst, COLOR_HSV2BGR);
    return dst;
}

Mat extractVChannel(const Mat& bgr)
{
    if (bgr.channels() == 1) return bgr;
    Mat hsv;
    cvtColor(bgr, hsv, COLOR_BGR2HSV);
    vector<Mat> ch;
    split(hsv, ch);
    return ch[2];
}

// 在同一张图里画出原图、BGR 均衡和 HSV 均衡的 V 通道直方图
Mat drawVChannelHist(const Mat& orig, const Mat& bgrEq, const Mat& hsvEq)
{
    const int histSize = 256;
    const float range[] = { 0.0f, 256.0f };
    const float* histRange = range;

    auto calcV = [&](const Mat& img) {
        Mat v = extractVChannel(img);
        Mat h;
        calcHist(&v, 1, nullptr, Mat(), h, 1, &histSize, &histRange);
        return h;
    };

    Mat hOrig = calcV(orig);
    Mat hBgr = calcV(bgrEq);
    Mat hHsv = calcV(hsvEq);

    double m1 = 0, m2 = 0, m3 = 0;
    minMaxLoc(hOrig, nullptr, &m1);
    minMaxLoc(hBgr, nullptr, &m2);
    minMaxLoc(hHsv, nullptr, &m3);
    double maxVal = max({ m1, m2, m3, 1.0 });

    const int w = 768, h = 400;
    const int topPad = 48, botPad = 24;
    const int plotH = h - topPad - botPad;
    Mat canvas(h, w, CV_8UC3, Scalar(18, 18, 18));

    auto drawCurve = [&](const Mat& hist, const Scalar& color, int thick) {
        for (int i = 1; i < histSize; ++i) {
            int x1 = cvRound((i - 1) * double(w - 1) / 255.0);
            int x2 = cvRound(i * double(w - 1) / 255.0);
            int y1 = h - botPad - cvRound(hist.at<float>(i - 1) / maxVal * plotH);
            int y2 = h - botPad - cvRound(hist.at<float>(i) / maxVal * plotH);
            line(canvas, Point(x1, y1), Point(x2, y2), color, thick, LINE_AA);
        }
    };

    drawCurve(hOrig, Scalar(165, 165, 165), 1);
    drawCurve(hBgr, Scalar(0, 140, 255), 2);
    drawCurve(hHsv, Scalar(60, 230, 60), 2);

    putText(canvas, "V-Channel Histogram: Gray=Orig, Orange=BGR-Eq, Green=HSV-Eq",
            Point(16, 30), FONT_HERSHEY_SIMPLEX, 0.58, Scalar(220, 220, 220), 1, LINE_AA);

    return canvas;
}

} // namespace

int main(int argc, char** argv)
{
    SetConsoleOutputCP(CP_UTF8);
    utils::logging::setLogLevel(utils::logging::LOG_LEVEL_SILENT);

    string path = "D:/homework/Machine Vision/class3_test2/lena.png";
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
    cout << "输入图像：" << path << " (" << src.cols << " x " << src.rows
         << ", ch=" << src.channels() << ")" << endl;

    Mat eqBgr = equalizeHistBGR(src);
    Mat eqHsv = equalizeHistHSV(src);
    Mat histImg = drawVChannelHist(src, eqBgr, eqHsv);

    Mat compare;
    hconcat(vector<Mat>{ src, eqBgr, eqHsv }, compare);

    std::error_code ec;
    std::filesystem::path outDir = std::filesystem::absolute(path).parent_path() / "output";
    std::filesystem::create_directories(outDir, ec);

    imwrite((outDir / "1_eq_bgr.png").string(), eqBgr);
    imwrite((outDir / "2_eq_hsv.png").string(), eqHsv);
    imwrite((outDir / "3_compare.png").string(), compare);
    imwrite((outDir / "4_v_hist.png").string(), histImg);
    cout << "结果已保存到：" << outDir.string() << endl;

    if (!noGui) {
        imshow("src", src);
        imshow("BGR Equalized", eqBgr);
        imshow("HSV-V Equalized", eqHsv);
        imshow("V-Channel Histogram", histImg);
        waitKey(0);
    }
    return 0;
}
