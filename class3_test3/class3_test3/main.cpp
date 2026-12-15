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
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

using namespace cv;
using namespace std;

namespace {

Mat gammaLut(const Mat& src, double gamma)
{
    array<uchar, 256> lut{};
    for (int i = 0; i < 256; ++i) {
        lut[i] = saturate_cast<uchar>(cvRound(pow(i / 255.0, gamma) * 255.0));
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

double estimateDarkGamma(const Mat& bgr)
{
    Mat gray;
    if (bgr.channels() == 3) cvtColor(bgr, gray, COLOR_BGR2GRAY);
    else gray = bgr;

    double sum = 0.0;
    long long cnt = 0;
    for (int y = 0; y < gray.rows; ++y) {
        const uchar* row = gray.ptr<uchar>(y);
        for (int x = 0; x < gray.cols; ++x) {
            if (row[x] >= 2 && row[x] <= 80) {
                sum += row[x];
                ++cnt;
            }
        }
    }
    if (cnt == 0) return 0.30;

    double meanNorm = clamp((sum / cnt) / 255.0, 0.01, 0.45);
    return clamp(log(0.48) / log(meanNorm), 0.18, 0.45);
}

// 拼四张不同 gamma 参数的对比图，方便挑出最清晰的参数
Mat buildGammaGrid(const Mat& src, const vector<double>& gammas)
{
    const int tileW = 640;
    const int tileH = max(1, cvRound(src.rows * double(tileW) / src.cols));
    vector<Mat> tiles;

    for (double g : gammas) {
        Mat res = gammaLut(src, g);
        Mat small;
        resize(res, small, Size(tileW, tileH), 0, 0, INTER_AREA);

        ostringstream oss;
        oss << "gamma=" << fixed << setprecision(2) << g;
        putText(small, oss.str(), Point(16, 36), FONT_HERSHEY_SIMPLEX,
                1.0, Scalar(0, 255, 255), 2, LINE_AA);
        tiles.push_back(small);
    }

    Mat topRow, botRow, grid;
    hconcat(tiles[0], tiles[1], topRow);
    hconcat(tiles[2], tiles[3], botRow);
    vconcat(topRow, botRow, grid);
    return grid;
}

} // namespace

int main(int argc, char** argv)
{
    SetConsoleOutputCP(CP_UTF8);
    utils::logging::setLogLevel(utils::logging::LOG_LEVEL_SILENT);

    string path = "D:/homework/Machine Vision/class3_test3/image.jpg";
    double userGamma = -1.0;
    bool noGui = false;

    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        if (arg == "--no-gui") {
            noGui = true;
        } else if (arg.rfind("--gamma=", 0) == 0) {
            userGamma = stod(arg.substr(8));
        } else {
            path = arg;
        }
    }

    Mat src = imread(path, IMREAD_COLOR);
    if (src.empty()) {
        cout << "打不开图片：" << path << endl;
        return -1;
    }

    double bestGamma = (userGamma > 0.0) ? userGamma : estimateDarkGamma(src);
    Mat revealed = gammaLut(src, bestGamma);
    Mat grid = buildGammaGrid(src, { 0.50, 0.30, 0.20, 0.12 });

    // 截出右侧暗部文字区域做前后对比
    Rect roi(cvRound(src.cols * 0.62), cvRound(src.rows * 0.32),
             cvRound(src.cols * 0.34), cvRound(src.rows * 0.20));
    roi &= Rect(0, 0, src.cols, src.rows);
    Mat cropCompare;
    if (!roi.empty()) {
        Mat c1 = src(roi).clone();
        Mat c2 = revealed(roi).clone();
        putText(c1, "Orig", Point(10, 26), FONT_HERSHEY_SIMPLEX, 0.7, Scalar(0, 255, 255), 2, LINE_AA);
        ostringstream oss;
        oss << "gamma=" << fixed << setprecision(2) << bestGamma;
        putText(c2, oss.str(), Point(10, 26), FONT_HERSHEY_SIMPLEX, 0.7, Scalar(0, 255, 255), 2, LINE_AA);
        vconcat(c1, c2, cropCompare);
    }

    cout << "输入图像：" << path << " (" << src.cols << " x " << src.rows << ")" << endl;
    cout << fixed << setprecision(3) << "自适应选定 gamma = " << bestGamma << endl;

    std::error_code ec;
    std::filesystem::path outDir = std::filesystem::absolute(path).parent_path() / "output";
    std::filesystem::create_directories(outDir, ec);

    imwrite((outDir / "1_gamma_revealed.png").string(), revealed);
    imwrite((outDir / "2_gamma_grid.png").string(), grid);
    if (!cropCompare.empty()) {
        imwrite((outDir / "3_text_compare.png").string(), cropCompare);
    }
    cout << "结果已保存到：" << outDir.string() << endl;

    if (!noGui) {
        imshow("gamma grid", grid);
        imshow("gamma revealed", revealed);
        if (!cropCompare.empty()) imshow("text compare", cropCompare);
        waitKey(0);
    }
    return 0;
}
