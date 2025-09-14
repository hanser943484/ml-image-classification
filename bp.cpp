#include <opencv2/opencv.hpp>
#include "mnist_utils.h"
#include <cmath>
#include <random>
#include <omp.h>

using namespace cv;
using namespace std;

// 高效BP神经网络类
class BPNeuralNetwork {
private:
    int inputSize;          // 输入层大小
    int hiddenSize;         // 隐藏层大小
    int outputSize;         // 输出层大小
    float learningRate;     // 学习率
    int maxEpochs;          // 最大迭代次数
    int batchSize;          // 批处理大小

    // 网络参数
    Mat weightsInputHidden; // 输入层到隐藏层权重
    Mat weightsHiddenOutput;// 隐藏层到输出层权重
    Mat biasHidden;         // 隐藏层偏置
    Mat biasOutput;         // 输出层偏置

    // Sigmoid激活函数
    float sigmoid(float x) const {
        return 1.0f / (1.0f + exp(-x));
    }

    // Sigmoid的导数
    float sigmoidDerivative(float x) const {
        return x * (1 - x);
    }

    // 初始化权重
    void initializeWeights(Mat& weights, int rows, int cols) {
        weights.create(rows, cols, CV_32FC1);
        float range = sqrt(6.0f / (rows + cols));
        randu(weights, -range, range);
    }

public:
    BPNeuralNetwork(int input, int hidden, int output,
        float lr = 0.1, int epochs = 50, int batch = 512)
        : inputSize(input), hiddenSize(hidden), outputSize(output),
        learningRate(lr), maxEpochs(epochs), batchSize(batch) {
    }

    // 训练神经网络
    void train(const Mat& trainData, const Mat& trainLabels) {
        initializeWeights(weightsInputHidden, hiddenSize, inputSize);
        initializeWeights(weightsHiddenOutput, outputSize, hiddenSize);
        biasHidden = Mat::zeros(hiddenSize, 1, CV_32FC1);
        biasOutput = Mat::zeros(outputSize, 1, CV_32FC1);

        // one-hot编码
        Mat oneHotLabels = Mat::zeros(trainLabels.rows, outputSize, CV_32FC1);
        for (int i = 0; i < trainLabels.rows; i++) {
            int label = trainLabels.at<int>(i);
            oneHotLabels.at<float>(i, label) = 1.0f;
        }

        vector<int> indices(trainData.rows);
        iota(indices.begin(), indices.end(), 0);
        mt19937 rng(random_device{}());

        Mat batchInputs, batchTargets;
        for (int epoch = 0; epoch < maxEpochs; epoch++) {
            shuffle(indices.begin(), indices.end(), rng);

            for (int i = 0; i < trainData.rows; i += batchSize) {
                int end = min(i + batchSize, trainData.rows);
                int currentBatchSize = end - i;

                // 批量数据
                batchInputs = Mat(currentBatchSize, inputSize, CV_32FC1);
                batchTargets = Mat(currentBatchSize, outputSize, CV_32FC1);
                for (int j = 0; j < currentBatchSize; j++) {
                    trainData.row(indices[i + j]).copyTo(batchInputs.row(j));
                    oneHotLabels.row(indices[i + j]).copyTo(batchTargets.row(j));
                }

                // 前向传播
                Mat hiddenActivation = batchInputs * weightsInputHidden.t();
                hiddenActivation = hiddenActivation + repeat(biasHidden.t(), currentBatchSize, 1);
                Mat hiddenOutput;
                cv::exp(-hiddenActivation, hiddenActivation);
                hiddenOutput = 1.0 / (1.0 + hiddenActivation);

                Mat outputActivation = hiddenOutput * weightsHiddenOutput.t();
                outputActivation = outputActivation + repeat(biasOutput.t(), currentBatchSize, 1);
                Mat output;
                cv::exp(-outputActivation, outputActivation);
                output = 1.0 / (1.0 + outputActivation);

                // 反向传播
                Mat outputError = batchTargets - output;
                Mat outputDelta = outputError.mul(output.mul(1.0 - output)); // sigmoid导数

                Mat hiddenError = outputDelta * weightsHiddenOutput;
                Mat hiddenDelta = hiddenError.mul(hiddenOutput.mul(1.0 - hiddenOutput));

                // 梯度
               // 梯度
                Mat gradWeightsHiddenOutput = outputDelta.t() * hiddenOutput;
                Mat gradWeightsInputHidden = hiddenDelta.t() * batchInputs;

                // 计算偏置梯度，确保为列向量
                Mat gradBiasOutputCol, gradBiasHiddenCol;
                reduce(outputDelta, gradBiasOutputCol, 0, REDUCE_SUM, CV_32F);
                gradBiasOutputCol = gradBiasOutputCol.t();
                gradBiasOutputCol = gradBiasOutputCol.reshape(1, outputSize);

                reduce(hiddenDelta, gradBiasHiddenCol, 0, REDUCE_SUM, CV_32F);
                gradBiasHiddenCol = gradBiasHiddenCol.t();
                gradBiasHiddenCol = gradBiasHiddenCol.reshape(1, hiddenSize);

                // 更新
                float scale = learningRate / currentBatchSize;
                weightsHiddenOutput += scale * gradWeightsHiddenOutput;
                weightsInputHidden += scale * gradWeightsInputHidden;
                biasOutput += scale * gradBiasOutputCol;
                biasHidden += scale * gradBiasHiddenCol;

            }

            if (epoch % 5 == 0) {
                cout << "Epoch " << epoch << "/" << maxEpochs << " completed" << endl;
            }
        }
    }


    // 预测
    Mat predict(const Mat& testData) {
        Mat predictions(testData.rows, 1, CV_32SC1);

#pragma omp parallel for
        for (int i = 0; i < testData.rows; i++) {
            // 前向传播
            const float* input = testData.ptr<float>(i);

            // 计算隐藏层激活
            Mat hiddenActivation = weightsInputHidden * Mat(inputSize, 1, CV_32FC1, (void*)input) + biasHidden;
            Mat hiddenOutput(hiddenSize, 1, CV_32FC1);
#pragma omp simd
            for (int k = 0; k < hiddenSize; k++) {
                hiddenOutput.at<float>(k) = sigmoid(hiddenActivation.at<float>(k));
            }

            // 计算输出层激活
            Mat outputActivation = weightsHiddenOutput * hiddenOutput + biasOutput;
            Mat output(outputSize, 1, CV_32FC1);
#pragma omp simd
            for (int k = 0; k < outputSize; k++) {
                output.at<float>(k) = sigmoid(outputActivation.at<float>(k));
            }

            // 找到最大概率的类别
            Point maxLoc;
            minMaxLoc(output, nullptr, nullptr, nullptr, &maxLoc);
            predictions.at<int>(i) = maxLoc.y;
        }

        return predictions;
    }


    // 预测得分（每个样本每个类别的概率/激活值）
    Mat predict_scores(const Mat& testData) {
        Mat scores(testData.rows, outputSize, CV_32FC1);

#pragma omp parallel for
        for (int i = 0; i < testData.rows; i++) {
            const float* input = testData.ptr<float>(i);

            // 隐藏层
            Mat hiddenActivation = weightsInputHidden * Mat(inputSize, 1, CV_32FC1, (void*)input) + biasHidden;
            Mat hiddenOutput(hiddenSize, 1, CV_32FC1);
            for (int k = 0; k < hiddenSize; k++) {
                hiddenOutput.at<float>(k) = sigmoid(hiddenActivation.at<float>(k));
            }

            // 输出层
            Mat outputActivation = weightsHiddenOutput * hiddenOutput + biasOutput;
            Mat output(outputSize, 1, CV_32FC1);
            for (int k = 0; k < outputSize; k++) {
                output.at<float>(k) = sigmoid(outputActivation.at<float>(k));
            }

            // 复制到scores矩阵
            for (int k = 0; k < outputSize; k++) {
                scores.at<float>(i, k) = output.at<float>(k);
            }
        }
        return scores;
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

    // 使用部分数据加速训练和测试
    int sampleSize = 18000; 
    Mat sampledTrainData = trainImages.rowRange(0, min(sampleSize, trainImages.rows));
    Mat sampledTrainLabels = trainLabels.rowRange(0, min(sampleSize, trainImages.rows));

    cout << "训练数据维度: " << sampledTrainData.rows << "x" << sampledTrainData.cols << endl;
    cout << "测试数据维度: " << testImages.rows << "x" << testImages.cols << endl;

    // 创建并训练BP神经网络
    int inputSize = sampledTrainData.cols;   // 输入层大小 (784)
    int hiddenSize = 256;                    // 隐藏层大小128
    int outputSize = 10;                     // 输出层大小 (10个类别)

    BPNeuralNetwork bpnn(inputSize, hiddenSize, outputSize, 0.1, 30, 256);

    cout << "开始训练BP神经网络..." << endl;
    auto start = chrono::high_resolution_clock::now();
    bpnn.train(sampledTrainData, sampledTrainLabels);
    auto end = chrono::high_resolution_clock::now();
    auto duration = chrono::duration_cast<chrono::seconds>(end - start);
    cout << "训练完成, 耗时: " << duration.count() << " 秒" << endl;

    // 预测并评估
    int testSize = 3000; 
    Mat testSamples = testImages.rowRange(0, min(testSize, testImages.rows));
    Mat testLabelsSub = testLabels.rowRange(0, min(testSize, testImages.rows));

    cout << "开始预测..." << endl;
    start = chrono::high_resolution_clock::now();
    Mat predictions = bpnn.predict(testSamples);
    end = chrono::high_resolution_clock::now();
    auto pred_duration = chrono::duration_cast<chrono::milliseconds>(end - start);
    cout << "预测完成, 耗时: " << pred_duration.count() / 1000.0 << " 秒" << endl;

    cout << "开始预测得分..." << endl;
    start = chrono::high_resolution_clock::now();
    Mat scores = bpnn.predict_scores(testSamples);
    end = chrono::high_resolution_clock::now();
    auto score_duration = chrono::duration_cast<chrono::milliseconds>(end - start);
    cout << "预测完成, 耗时: " << score_duration.count() / 1000.0 << " 秒" << endl;

    evaluate("BP Neural Network", predictions, testLabelsSub, scores);




    return 0;
}