#include "mnist_utils.h"
#include <opencv2/opencv.hpp>

using namespace cv;
using namespace std;

// 高效决策树实现
class FastDecisionTree {
    struct Node {
        int feature = -1;   // 分割特征
        float thresh = 0;   // 分割阈值
        int label = -1;     // 叶节点标签
        Node* left = nullptr;
        Node* right = nullptr;
        vector<float> class_probs; // 叶节点类别概率分布
    };

    Node* root = nullptr;
    int max_depth = 20;
    int min_samples = 10;
    int max_features = 28;  // 默认使用sqrt(784)个特征
    mt19937 rng;            // Mersenne Twister随机数生成器

    // 计算基尼不纯度（优化版）
    float gini(Mat& labels) {
        int counts[10] = {0};
        const int* ptr = labels.ptr<int>();
        
        #pragma omp simd
        for (int i = 0; i < labels.rows; i++) {
            counts[ptr[i]]++;
        }

        float imp = 1.0f;
        for (int c = 0; c < 10; c++) {
            float p = counts[c] / static_cast<float>(labels.rows);
            imp -= p * p;
        }
        return imp;
    }

    // 寻找最佳分割（使用特征采样和并行优化）
    void findBestSplit(Mat& data, Mat& labels, vector<int>& indices, 
                       int& best_feature, float& best_thresh, float& best_gain) {
        best_gain = 0;
        best_feature = -1;
        const int num_samples = indices.size();
        const int num_features = data.cols;

        // 随机选择特征子集
        vector<int> features(num_features);
        iota(features.begin(), features.end(), 0);
        shuffle(features.begin(), features.end(), rng);
        int feature_count = min(max_features, num_features);

        // 并行处理特征
        vector<float> gains(feature_count, 0);
        vector<int> best_features(feature_count, -1);
        vector<float> best_thresholds(feature_count, 0);

        #pragma omp parallel for schedule(dynamic)
        for (int fi = 0; fi < feature_count; fi++) {
            int f = features[fi];
            float max_gain = 0;
            float best_t = 0;

            // 只检查部分样本点作为候选阈值
            for (int i = 0; i < min(100, num_samples); i++) {
                int idx_idx = rng() % num_samples;
                int sample_idx = indices[idx_idx];
                float thresh = data.at<float>(sample_idx, f);

                int left_count = 0, right_count = 0;
                int left_labels[10] = {0}, right_labels[10] = {0};

                // 快速统计分布
                for (int j = 0; j < num_samples; j++) {
                    int idx = indices[j];
                    int label = labels.at<int>(idx);
                    if (data.at<float>(idx, f) <= thresh) {
                        left_labels[label]++;
                        left_count++;
                    } else {
                        right_labels[label]++;
                        right_count++;
                    }
                }

                if (left_count == 0 || right_count == 0) continue;

                // 计算基尼增益
                float left_gini = 1.0f, right_gini = 1.0f;
                for (int c = 0; c < 10; c++) {
                    if (left_count > 0) {
                        float p = left_labels[c] / static_cast<float>(left_count);
                        left_gini -= p * p;
                    }
                    if (right_count > 0) {
                        float p = right_labels[c] / static_cast<float>(right_count);
                        right_gini -= p * p;
                    }
                }

                float gain = gini(labels) - 
                            ((left_gini * left_count) + 
                             (right_gini * right_count)) / num_samples;

                if (gain > max_gain) {
                    max_gain = gain;
                    best_t = thresh;
                }
            }

            gains[fi] = max_gain;
            best_features[fi] = f;
            best_thresholds[fi] = best_t;
        }

        // 找出最佳增益
        auto max_it = max_element(gains.begin(), gains.end());
        if (*max_it > 0) {
            int idx = distance(gains.begin(), max_it);
            best_gain = gains[idx];
            best_feature = best_features[idx];
            best_thresh = best_thresholds[idx];
        }
    }

    // 创建叶节点辅助函数
    Node* createLeaf(Mat& labels, vector<int>& indices) {
        Node* leaf = new Node();
        int counts[10] = { 0 };

        // 统计各类别样本数
        for (int idx : indices) {
            counts[labels.at<int>(idx)]++;
        }

        // 确定多数类别作为预测标签
        leaf->label = max_element(counts, counts + 10) - counts;

        // 计算类别概率分布
        leaf->class_probs.resize(10, 0.0f);
        int total = indices.size();
        if (total > 0) {
            for (int c = 0; c < 10; ++c) {
                leaf->class_probs[c] = static_cast<float>(counts[c]) / total;
            }
        }

        return leaf;
    }

    // 递归构建树
    Node* buildTree(Mat& data, Mat& labels, vector<int>& indices, int depth) {
        Node* node = new Node();

        // 终止条件1：达到最大深度或最小样本数
        if (depth >= max_depth || indices.size() <= min_samples) {
            return createLeaf(labels, indices);
        }

        // 寻找最佳分割
        int best_feature;
        float best_thresh, best_gain;
        findBestSplit(data, labels, indices, best_feature, best_thresh, best_gain);

        // 终止条件2：无有效分裂
        if (best_feature == -1) {
            return createLeaf(labels, indices);
        }

        // 预分配空间避免多次分配
        vector<int> left_indices, right_indices;
        left_indices.reserve(indices.size());
        right_indices.reserve(indices.size());

        // 分割样本索引
        for (int idx : indices) {
            if (data.at<float>(idx, best_feature) <= best_thresh) {
                left_indices.push_back(idx);
            } else {
                right_indices.push_back(idx);
            }
        }

        // 终止条件3：分裂后子集过小
        if (left_indices.size() < min_samples || right_indices.size() < min_samples) {
            return createLeaf(labels, indices);
        }

        // 创建节点并递归构建子树
        node->feature = best_feature;
        node->thresh = best_thresh;
        node->left = buildTree(data, labels, left_indices, depth + 1);
        node->right = buildTree(data, labels, right_indices, depth + 1);

        return node;
    }

public:
    FastDecisionTree(int depth = 20, int samples = 10, int features = 28) 
        : max_depth(depth), min_samples(samples), max_features(features), 
          rng(random_device{}()) {}

    ~FastDecisionTree() {
        // 递归删除树
        function<void(Node*)> deleteTree = [&](Node* node) {
            if (node) {
                deleteTree(node->left);
                deleteTree(node->right);
                delete node;
            }
        };
        deleteTree(root);
    }

    void train(Mat& data, Mat& labels) {
        // 创建样本索引
        vector<int> indices(data.rows);
        iota(indices.begin(), indices.end(), 0);
        
        // 构建树
        root = buildTree(data, labels, indices, 0);
    }

    //高效预测
    void predict_with_scores(const Mat& testData, Mat& predictions, Mat& scores) {
        int num_samples = testData.rows;
        int num_classes = 10;
        predictions.create(num_samples, 1, CV_32SC1);
        scores.create(num_samples, num_classes, CV_32F);

#pragma omp parallel for
        for (int i = 0; i < num_samples; ++i) {
            const float* row = testData.ptr<float>(i);
            Node* node = root;
            while (node->label == -1) {
                if (row[node->feature] <= node->thresh) {
                    node = node->left;
                }
                else {
                    node = node->right;
                }
            }
            predictions.at<int>(i) = node->label;
            for (int c = 0; c < num_classes; ++c) {
                scores.at<float>(i, c) = node->class_probs[c];
            }
        }
    }

};

// 主函数
int main() {
    // 启用OpenMP并设置线程数
    omp_set_num_threads(omp_get_max_threads());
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

    //选择固定数量的数据
    int train_num = 18000;  // 使用6000个样本训练
    int test_num = 3000;   // 使用1000个样本测试

    // 确保不超过实际数据量
    train_num = min(train_num, trainImages.rows);
    test_num = min(test_num, testImages.rows);

    // 截取指定数量的样本
    trainImages = trainImages.rowRange(0, train_num);
    trainLabels = trainLabels.rowRange(0, train_num);
    testImages = testImages.rowRange(0, test_num);
    testLabels = testLabels.rowRange(0, test_num);
    
    // 创建并训练决策树
    FastDecisionTree myDT(20, 10);
    
    cout << "开始训练决策树..." << endl;
    auto start = chrono::high_resolution_clock::now();
    myDT.train(trainImages, trainLabels);
    auto end = chrono::high_resolution_clock::now();
    auto duration = chrono::duration_cast<chrono::seconds>(end - start);
    cout << "训练完成, 耗时: " << duration.count() << " 秒" << endl;



    // 预测并评估
    cout << "开始预测及输出分数..." << endl;
    start = chrono::high_resolution_clock::now();
    Mat dtPredictions, dtScores;
    myDT.predict_with_scores(testImages, dtPredictions, dtScores);
    end = chrono::high_resolution_clock::now();
    auto duration_ms = chrono::duration_cast<chrono::milliseconds>(end - start);
    cout << "预测完成, 耗时: " << duration_ms.count() << " 毫秒" << endl;


    evaluate("Optimized Decision Tree", dtPredictions, testLabels, dtScores);


    return 0;
}