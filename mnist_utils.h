// mnist_utils.h
#ifndef MNIST_UTILS_H
#define MNIST_UTILS_H

#include <opencv2/opencv.hpp>
#include <fstream>
#include <iostream>
#include <vector>
#include <algorithm>
#include <chrono>
#include <numeric>
#include <random>
#include <omp.h>
#include <cmath>

// 反转整数字节顺序
inline int reverseInt(int i) {
    unsigned char c1, c2, c3, c4;
    c1 = i & 255;
    c2 = (i >> 8) & 255;
    c3 = (i >> 16) & 255;
    c4 = (i >> 24) & 255;
    return ((int)c1 << 24) + ((int)c2 << 16) + ((int)c3 << 8) + c4;
}

// 读取MNIST图像数据
inline void read_mnist_images(const std::string& filename, cv::Mat& images) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "无法打开文件: " << filename << std::endl;
        return;
    }

    int magic_number = 0;
    int num_images = 0;
    int rows = 0;
    int cols = 0;

    file.read((char*)&magic_number, sizeof(magic_number));
    magic_number = reverseInt(magic_number);

    file.read((char*)&num_images, sizeof(num_images));
    num_images = reverseInt(num_images);

    file.read((char*)&rows, sizeof(rows));
    rows = reverseInt(rows);

    file.read((char*)&cols, sizeof(cols));
    cols = reverseInt(cols);

    // 读取所有像素数据
    size_t total_pixels = static_cast<size_t>(num_images) * rows * cols;
    std::vector<uchar> buffer(total_pixels);
    file.read(reinterpret_cast<char*>(buffer.data()), total_pixels);

    // 创建矩阵并归一化
    images.create(num_images, rows * cols, CV_32FC1);

#pragma omp parallel for
    for (int i = 0; i < num_images; ++i) {
        float* row_ptr = images.ptr<float>(i);
        const uchar* src = buffer.data() + i * rows * cols;

        // 归一化到[0,1]
#pragma omp simd
        for (int j = 0; j < rows * cols; ++j) {
            row_ptr[j] = src[j] * (1.0f / 255.0f);
        }
    }
}

// 读取MNIST标签数据
inline void read_mnist_labels(const std::string& filename, cv::Mat& labels) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "无法打开文件: " << filename << std::endl;
        return;
    }

    int magic_number = 0;
    int num_labels = 0;

    file.read((char*)&magic_number, sizeof(magic_number));
    magic_number = reverseInt(magic_number);

    file.read((char*)&num_labels, sizeof(num_labels));
    num_labels = reverseInt(num_labels);

    // 读取所有标签
    std::vector<uchar> buffer(num_labels);
    file.read(reinterpret_cast<char*>(buffer.data()), num_labels);

    // 创建矩阵
    labels.create(num_labels, 1, CV_32SC1);

#pragma omp parallel for
    for (int i = 0; i < num_labels; ++i) {
        labels.at<int>(i) = buffer[i];
    }
}

// 计算AUC和输出ROC数据
inline float computeAUC(const std::vector<float>& fpr, const std::vector<float>& tpr) {
    float auc = 0.0f;
    for (size_t i = 1; i < fpr.size(); ++i) {
        float width = fpr[i] - fpr[i - 1];
        float height = (tpr[i] + tpr[i - 1]) / 2.0f;
        auc += width * height;
    }
    return auc;
}

// 评估函数
inline void evaluate(const std::string& modelName,
    const cv::Mat& predictions,
    const cv::Mat& testLabels,
    const cv::Mat& scores) {

    const int numClasses = 10;
    std::vector<int> tp(numClasses, 0);
    std::vector<int> fp(numClasses, 0);
    std::vector<int> fn(numClasses, 0);
    int correct = 0;

    if (predictions.rows != testLabels.rows || scores.rows != testLabels.rows || scores.cols != numClasses) {
        std::cerr << "错误: 预测结果和标签数量不匹配或分数矩阵维度错误!" << std::endl;
        return;
    }

#pragma omp parallel for reduction(+:correct)
    for (int i = 0; i < predictions.rows; ++i) {
        int predicted = predictions.at<int>(i);
        int actual = testLabels.at<int>(i);

        if (predicted == actual) {
            correct++;
#pragma omp atomic
            tp[actual]++;
        }
        else {
#pragma omp atomic
            fp[predicted]++;
#pragma omp atomic
            fn[actual]++;
        }
    }

    float accuracy = static_cast<float>(correct) / predictions.rows;
    double macroPrecision = 0.0;
    double macroRecall = 0.0;

    for (int c = 0; c < numClasses; ++c) {
        double denomP = tp[c] + fp[c];
        double precision = (denomP > 0) ? static_cast<double>(tp[c]) / denomP : 0.0;
        macroPrecision += precision;

        double denomR = tp[c] + fn[c];
        double recall = (denomR > 0) ? static_cast<double>(tp[c]) / denomR : 0.0;
        macroRecall += recall;
    }

    macroPrecision /= numClasses;
    macroRecall /= numClasses;
    double macroF1 = 2 * (macroPrecision * macroRecall) / (macroPrecision + macroRecall + 1e-9);

    // 计算每个类别的ROC点
    std::vector<std::vector<float>> all_fpr(numClasses), all_tpr(numClasses);
    double macroAUC = 0.0;

    for (int c = 0; c < numClasses; c++) {
        std::vector<float> fpr, tpr;
        std::vector<float> positiveScores, negativeScores;

        for (int i = 0; i < scores.rows; i++) {
            float score = scores.at<float>(i, c);
            if (testLabels.at<int>(i) == c) {
                positiveScores.push_back(score);
            }
            else {
                negativeScores.push_back(score);
            }
        }

        std::sort(positiveScores.begin(), positiveScores.end(), std::greater<float>());
        std::sort(negativeScores.begin(), negativeScores.end(), std::greater<float>());

        fpr.push_back(0.0f);
        tpr.push_back(0.0f);

        size_t posIdx = 0;
        size_t negIdx = 0;
        int totalPos = positiveScores.size();
        int totalNeg = negativeScores.size();

        while (posIdx < positiveScores.size() || negIdx < negativeScores.size()) {
            float currentThreshold = std::numeric_limits<float>::max();

            if (posIdx < positiveScores.size()) {
                currentThreshold = std::min(currentThreshold, positiveScores[posIdx]);
            }
            if (negIdx < negativeScores.size()) {
                currentThreshold = std::min(currentThreshold, negativeScores[negIdx]);
            }

            while (posIdx < positiveScores.size() && positiveScores[posIdx] >= currentThreshold) {
                posIdx++;
            }
            while (negIdx < negativeScores.size() && negativeScores[negIdx] >= currentThreshold) {
                negIdx++;
            }

            float currentTPR = totalPos > 0 ? static_cast<float>(posIdx) / totalPos : 0.0f;
            float currentFPR = totalNeg > 0 ? static_cast<float>(negIdx) / totalNeg : 0.0f;

            fpr.push_back(currentFPR);
            tpr.push_back(currentTPR);
        }

        fpr.push_back(1.0f);
        tpr.push_back(1.0f);

        // 保存每类的ROC点
        all_fpr[c] = fpr;
        all_tpr[c] = tpr;

        // 计算AUC
        float auc = 0.0f;
        for (size_t i = 1; i < fpr.size(); ++i) {
            float width = fpr[i] - fpr[i - 1];
            float height = (tpr[i] + tpr[i - 1]) / 2.0f;
            auc += width * height;
        }
        macroAUC += auc;
    }
    macroAUC /= numClasses;

    // 计算宏平均ROC曲线（插值法，取1000个点）
    std::vector<float> mean_fpr(1001), mean_tpr(1001, 0.0f);
    for (int i = 0; i <= 1000; ++i) {
        mean_fpr[i] = i / 1000.0f;
    }
    for (int c = 0; c < numClasses; ++c) {
        std::vector<float>& fpr = all_fpr[c];
        std::vector<float>& tpr = all_tpr[c];
        size_t idx = 0;
        for (int i = 0; i <= 1000; ++i) {
            float f = mean_fpr[i];
            // 线性插值
            while (idx + 1 < fpr.size() && fpr[idx + 1] < f) ++idx;
            float tpr_interp = 0.0f;
            if (idx + 1 < fpr.size() && fpr[idx + 1] > fpr[idx]) {
                float alpha = (f - fpr[idx]) / (fpr[idx + 1] - fpr[idx]);
                tpr_interp = tpr[idx] + alpha * (tpr[idx + 1] - tpr[idx]);
            }
            else {
                tpr_interp = tpr[idx];
            }
            mean_tpr[i] += tpr_interp;
        }
    }
    for (int i = 0; i <= 1000; ++i) {
        mean_tpr[i] /= numClasses;
    }

    // 输出宏平均ROC曲线到文件
    std::string macroRocFile = modelName + "_macro_roc.txt";
    std::ofstream rocFile(macroRocFile);
    if (rocFile.is_open()) {
        rocFile << "FPR\tTPR" << std::endl;
        for (int i = 0; i <= 1000; ++i) {
            rocFile << mean_fpr[i] << "\t" << mean_tpr[i] << std::endl;
        }
        rocFile.close();
    }
    else {
        std::cerr << "无法写入宏平均ROC文件: " << macroRocFile << std::endl;
    }

    // 输出评估结果
    std::cout << "\n=== " << modelName << " 评估结果 ===" << std::endl;
    std::cout << "样本数量: " << predictions.rows << std::endl;
    std::cout << "正确预测: " << correct << std::endl;
    std::cout << "准确率: " << accuracy * 100 << "%" << "\n"
        << "宏平均精确率: " << macroPrecision * 100 << "%" << "\n"
        << "宏平均召回率: " << macroRecall * 100 << "%" << "\n"
        << "宏平均F1分数: " << macroF1 * 100 << "%" << "\n"
        << "宏平均AUC: " << macroAUC * 100 << "%" << std::endl;
    std::cout << "宏平均ROC曲线已输出到: " << macroRocFile << std::endl;
    std::cout << "============================\n" << std::endl;
}


#endif // MNIST_UTILS_H