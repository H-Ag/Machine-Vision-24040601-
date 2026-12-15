#include <opencv2/opencv.hpp>
#include <opencv2/core/utils/logger.hpp>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <system_error>

using namespace cv;
using namespace std;

namespace {

// 逐像素归一化算幂次，单通道和三通道都能走同一套循环
Mat gammaDirect(const Mat& src, double gamma)
{
    Mat dst(src.size(), src.type());
    const int cols = src.cols * src.channels();
    for (int y = 0; y < src.rows; ++y) {
        const uchar* srow = src.ptr<uchar>(y);
        uchar* drow = dst.ptr<uchar>(y);
        for (int x = 0; x < cols; ++x) {
            double normVal = srow[x] / 255.0;
            double outVal = pow(normVal, gamma) * 255.0;
            drow[x] = saturate_cast<uchar>(cvRound(outVal));
        }
    }
    return dst;
}

// 先建 256 长度的查找表，遍历像素时直接下标取值
Mat gammaLut(const Mat& src, double gamma)
{
    array<uchar, 256> lut{};
    for (int i = 0; i < 256; ++i) {
        double normVal = i / 255.0;
        lut[i] = saturate_cast<uchar>(cvRound(pow(normVal, gamma) * 255.0));
    }

    Mat dst(src.size(), src.type());
    const int cols = src.cols * src.channels();
    for (int y = 0; y < src.rows; ++y) {
        const uchar* srow = src.ptr<uchar>(y);
        uchar* drow = dst.ptr<uchar>(y);
        for (int x = 0; x < cols; ++x) {
            drow[x] = lut[srow[x]];
        }
    }
    return dst;
}

} // namespace

int main(int argc, char** argv)
{
    SetConsoleOutputCP(CP_UTF8);
    utils::logging::setLogLevel(utils::logging::LOG_LEVEL_SILENT);

    string path = "D:/homework/Machine Vision/class3_test1/image.png";
    bool noGui = false;
    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        if (arg == "--no-gui") noGui = true;
        else path = arg;
    }

    Mat src = imread(path, IMREAD_UNCHANGED);
    if (src.empty()) {
        cout << "打不开图片：" << path << endl;
        return -1;
    }
    if (src.channels() == 4) {
        cvtColor(src, src, COLOR_BGRA2BGR);
    }

    const double gammaBright = 0.45;
    const double gammaDark = 2.2;

    auto t0 = chrono::steady_clock::now();
    Mat directBright = gammaDirect(src, gammaBright);
    auto t1 = chrono::steady_clock::now();
    Mat lutBright = gammaLut(src, gammaBright);
    auto t2 = chrono::steady_clock::now();

    Mat lutDark = gammaLut(src, gammaDark);

    double msDirect = chrono::duration<double, milli>(t1 - t0).count();
    double msLut = chrono::duration<double, milli>(t2 - t1).count();

    Mat diff;
    absdiff(directBright, lutBright, diff);
    double maxDiff = 0.0;
    minMaxLoc(diff.reshape(1), nullptr, &maxDiff);

    cout << "输入图像：" << path << " (" << src.cols << " x " << src.rows
         << ", ch=" << src.channels() << ")" << endl;
    cout << fixed << setprecision(3);
    cout << "直接遍历法耗时：" << msDirect << " ms" << endl;
    cout << "查表法(LUT)耗时：" << msLut << " ms，两法最大像素差：" << maxDiff << endl;

    Mat compare;
    hconcat(vector<Mat>{ src, lutBright, lutDark }, compare);

    std::error_code ec;
    std::filesystem::path outDir = std::filesystem::absolute(path).parent_path() / "output";
    std::filesystem::create_directories(outDir, ec);

    imwrite((outDir / "1_gamma_bright.png").string(), lutBright);
    imwrite((outDir / "2_gamma_dark.png").string(), lutDark);
    imwrite((outDir / "3_compare.png").string(), compare);
    cout << "结果已保存到：" << outDir.string() << endl;

    if (!noGui) {
        imshow("src", src);
        imshow("gamma=0.45", lutBright);
        imshow("gamma=2.2", lutDark);
        waitKey(0);
    }
    return 0;
}
