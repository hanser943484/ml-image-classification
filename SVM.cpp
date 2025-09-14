#include <opencv2/opencv.hpp>
#include<mnist_utils.h>

using namespace cv;
using namespace cv::ml;
using namespace std;


// 自定义SVM类，使用One-vs-Rest策略实现多分类
class MySVM {
private:
    vector<Mat> weights;  // 每个类别的权重向量，以矩阵形式存储
    vector<float> biases; // 每个类别的偏置
    float learning_rate;
    int max_iter;
    float C;
    int batch_size = 128; // 小批量大小

    // 创建二进制标签
    Mat createBinaryLabels(const Mat& labels, int target_class) {
        Mat binaryLabels(labels.rows, 1, CV_32SC1);
        for (int i = 0; i < labels.rows; ++i) {
            binaryLabels.at<int>(i) = (labels.at<int>(i) == target_class) ? 1 : -1;
        }
        return binaryLabels;
    }

public:
    MySVM(float lr, int iter, float c, int bs = 128)
        : learning_rate(lr), max_iter(iter), C(c), batch_size(bs) {
    }

    // 训练多分类SVM
    void train(const Mat& trainData, const Mat& trainLabels) {
        int num_classes = 10;
        int num_features = trainData.cols;
        weights.clear();
        biases.clear();

        // 初始化权重和偏置
        for (int c = 0; c < num_classes; ++c) {
            weights.push_back(Mat::zeros(1, num_features, CV_32FC1));
            biases.push_back(0.0f);
        }

        // 为每个类别创建二进制标签
        vector<Mat> binaryLabels;
        for (int c = 0; c < num_classes; ++c) {
            binaryLabels.push_back(createBinaryLabels(trainLabels, c));
        }

        Mat batchData(batch_size, num_features, CV_32FC1);
        Mat batchLabels(batch_size, 1, CV_32SC1);
        Mat scores(batch_size, 1, CV_32FC1);
        Mat cLabels(batch_size, 1, CV_32SC1);
        Mat gradient(1, num_features, CV_32FC1);

        // 小批量随机梯度下降
        for (int iter = 0; iter < max_iter; ++iter) {
            float lr = learning_rate * (1.0f - iter / static_cast<float>(max_iter)); // 学习率衰减

            // 随机打乱数据
            Mat shuffledData, shuffledLabels;
            vector<int> indices(trainData.rows);
            iota(indices.begin(), indices.end(), 0);
            randShuffle(indices);

            for (int i = 0; i < indices.size(); i += batch_size) {
                int end = min(i + batch_size, static_cast<int>(indices.size()));
                int current_batch_size = end - i;

                // 获取当前小批量
                for (int j = i, k = 0; j < end; ++j, ++k) {
                    trainData.row(indices[j]).copyTo(batchData.row(k));
                    trainLabels.row(indices[j]).copyTo(batchLabels.row(k));
                }



                // 为每个类别更新权重
                for (int c = 0; c < num_classes; ++c) {
                    // 计算当前类别的预测值
                    gemm(batchData.rowRange(0, current_batch_size), weights[c].t(), 1.0, Mat(), 0.0, scores.rowRange(0, current_batch_size)); // 矩阵乘法
                    scores.rowRange(0, current_batch_size) += biases[c];

                    // 获取当前类别的二进制标签
                    for (int k = 0; k < current_batch_size; ++k) {
                        cLabels.at<int>(k) = (batchLabels.at<int>(k) == c) ? 1 : -1;
                    }

                    // 计算梯度
                    gradient.setTo(0);
                    float bias_grad = 0.0f;
                    int valid_count = 0;

                    for (int k = 0; k < current_batch_size; ++k) {
                        float score = scores.at<float>(k);
                        int label = cLabels.at<int>(k);

                        if (label * score < 1.0f) {
                            // 计算梯度更新
                            gradient += label * batchData.row(k);
                            bias_grad += label;
                            valid_count++;
                        }
                    }

                    if (valid_count > 0) {
                        // 更新权重和偏置
                        gradient = (gradient * (C / valid_count)) - (weights[c] * (1.0f / batch_size));
                        weights[c] += lr * gradient;
                        biases[c] += lr * C * bias_grad / valid_count;
                    }
                }
            }
        }
    }

    //预测分数
    void predict_with_scores(const Mat& testData, Mat& predictions, Mat& scores) {
        int num_samples = testData.rows;
        int num_classes = weights.size();
        predictions.create(num_samples, 1, CV_32SC1);
        scores.create(num_samples, num_classes, CV_32F);

#pragma omp parallel for
        for (int i = 0; i < num_samples; ++i) {
            float max_score = -FLT_MAX;
            int predicted_class = -1;
            for (int c = 0; c < num_classes; ++c) {
                float score = testData.row(i).dot(weights[c]) + biases[c];  //线性SVM决策函数：w·x + b
                scores.at<float>(i, c) = score;
                if (score > max_score) {
                    max_score = score;
                    predicted_class = c;
                }
            }
            predictions.at<int>(i) = predicted_class;
        }
    }

};

// 主函数
int main() {
    // 加载MNIST数据集
    Mat trainImages, trainLabels;
    Mat testImages, testLabels;

    read_mnist_images("train-images.idx3-ubyte", trainImages);
    read_mnist_labels("train-labels.idx1-ubyte", trainLabels);
    read_mnist_images("t10k-images.idx3-ubyte", testImages);
    read_mnist_labels("t10k-labels.idx1-ubyte", testLabels);

    // 转换为合适的数据类型
    trainImages.convertTo(trainImages, CV_32F);
    testImages.convertTo(testImages, CV_32F);

    //选择固定数量的数据
    int train_num = 18000;  // 使用18000个样本训练
    int test_num = 3000;   // 使用3000个样本测试

    // 确保不超过实际数据量
    train_num = min(train_num, trainImages.rows);
    test_num = min(test_num, testImages.rows);

    // 截取指定数量的样本
    trainImages = trainImages.rowRange(0, train_num);
    trainLabels = trainLabels.rowRange(0, train_num);
    testImages = testImages.rowRange(0, test_num);
    testLabels = testLabels.rowRange(0, test_num);

    MySVM mySVM(0.01, 100, 10.0);

    cout << "开始训练SVM..." << endl;
    auto start = chrono::high_resolution_clock::now();
    mySVM.train(trainImages, trainLabels);
    auto end = chrono::high_resolution_clock::now();
    auto duration = chrono::duration_cast<chrono::seconds>(end - start);
    cout << "训练完成, 耗时: " << duration.count() << " 秒" << endl;

    // 预测并评估
    Mat predictions, scores;
    mySVM.predict_with_scores(testImages, predictions, scores);

    evaluate("SVM", predictions, testLabels, scores);


}