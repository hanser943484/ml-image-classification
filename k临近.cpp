#include <opencv2/opencv.hpp>
#include "mnist_utils.h"
#include <cmath>
#include <queue>
#include <omp.h>

using namespace cv;
using namespace std;

// 高效K近邻分类器
class KNNClassifier {
private:
    Mat trainData;      // 训练数据
    Mat trainLabels;    // 训练标签
    int k;              // K值
    int numThreads;     // 线程数

    // 计算平方欧氏距离（SIMD优化）
    float squaredDistance(const float* a, const float* b, int size) const {
        float dist = 0.0f;
#pragma omp simd reduction(+:dist)
        for (int i = 0; i < size; i++) {
            float diff = a[i] - b[i];
            dist += diff * diff;
        }
        return dist;
    }

public:
    KNNClassifier(int k = 5, int threads = 32) : k(k), numThreads(threads) {
        omp_set_num_threads(threads);
    }

    void train(const Mat& data, const Mat& labels) {
        trainData = data.clone();
        trainLabels = labels.clone();
    }

    // 批量预测和得分（高效实现）
    void predictBatchWithScores(const Mat& testData, Mat& predictions, Mat& scores) const {
        int numTest = testData.rows;
        int numTrain = trainData.rows;
        int numFeatures = trainData.cols;
        int numClasses = 10;

        predictions.create(numTest, 1, CV_32SC1);
        scores.create(numTest, numClasses, CV_32F);
        scores.setTo(0);

#pragma omp parallel for schedule(dynamic, 8)
        for (int i = 0; i < numTest; i++) {
            const float* testSample = testData.ptr<float>(i);

            // 计算所有距离
            vector<float> dists(numTrain);
#pragma omp simd
            for (int j = 0; j < numTrain; j++) {
                dists[j] = squaredDistance(testSample, trainData.ptr<float>(j), numFeatures);
            }

            // 取前k个最小距离的索引
            vector<int> indices(numTrain);
            iota(indices.begin(), indices.end(), 0);
            partial_sort(indices.begin(), indices.begin() + k, indices.end(),
                [&](int a, int b) { return dists[a] < dists[b]; });

            // 统计K个邻居的标签
            vector<int> counts(numClasses, 0);
            for (int j = 0; j < k; j++) {
                int idx = indices[j];
                int label = trainLabels.at<int>(idx);
                counts[label]++;
            }
            // 填充score
            for (int c = 0; c < numClasses; c++) {
                scores.at<float>(i, c) = static_cast<float>(counts[c]) / k;
            }
            // 预测标签
            predictions.at<int>(i) = max_element(counts.begin(), counts.end()) - counts.begin();
        }
    }
};


// 主函数
int main() {
    // 设置OpenMP线程数
    omp_set_num_threads(32);
    cout << "使用 " << omp_get_max_threads() << " 个线程进行计算" << endl;

    // 加载MNIST数据集
    Mat trainImages, trainLabels;
    Mat testImages, testLabels;

    cout << "加载训练数据..." << endl;
    read_mnist_images("train-images.idx3-ubyte", trainImages);
    read_mnist_labels("train-labels.idx1-ubyte", trainLabels);

    cout << "加载测试数据..." << endl;
    read_mnist_images("t10k-images.idx3-ubyte", testImages);
    read_mnist_labels("t10k-labels.idx1-ubyte", testLabels);

    // 转换为合适的类型
    trainImages.convertTo(trainImages, CV_32F);
    testImages.convertTo(testImages, CV_32F);


    int sampleSize = 18000; 
    Mat sampledTrainData = trainImages.rowRange(0, min(sampleSize, trainImages.rows));
    Mat sampledTrainLabels = trainLabels.rowRange(0, min(sampleSize, trainImages.rows));

    cout << "训练数据维度: " << sampledTrainData.rows << "x" << sampledTrainData.cols << endl;
    cout << "测试数据维度: " << testImages.rows << "x" << testImages.cols << endl;

    // 创建并训练KNN分类器
    KNNClassifier knn(5, 32);  // K=5, 8个线程

    cout << "开始训练KNN..." << endl;
    auto start = chrono::high_resolution_clock::now();
    knn.train(sampledTrainData, sampledTrainLabels);
    auto end = chrono::high_resolution_clock::now();
    auto duration = chrono::duration_cast<chrono::milliseconds>(end - start);
    cout << "训练完成, 耗时: " << duration.count() << " 毫秒" << endl;

    // 预测并评估（使用部分测试数据）
    int testSize = 3000; // 测试2000个样本
    Mat testSamples = testImages.rowRange(0, min(testSize, testImages.rows));
    Mat testLabelsSub = testLabels.rowRange(0, min(testSize, testImages.rows));

        // ...预测部分...
    cout << "开始预测..." << endl;
    start = chrono::high_resolution_clock::now();
    Mat predictions, scores;
    knn.predictBatchWithScores(testSamples, predictions, scores);
    end = chrono::high_resolution_clock::now();
    auto pred_duration = chrono::duration_cast<chrono::milliseconds>(end - start);
    cout << "预测完成, 耗时: " << pred_duration.count() / 1000.0 << " 秒" << endl;


    evaluate("KNN Classifier", predictions, testLabelsSub, scores);


    return 0;
}