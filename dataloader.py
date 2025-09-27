from sklearn.preprocessing import MinMaxScaler
import numpy as np
from torch.utils.data import Dataset
import scipy.io
import torch
from scipy.sparse import issparse

class BDGP(Dataset):
    def __init__(self, path):
        data1 = scipy.io.loadmat(path+'BDGP.mat')['X1'].astype(np.float32)
        data2 = scipy.io.loadmat(path+'BDGP.mat')['X2'].astype(np.float32)
        labels = scipy.io.loadmat(path+'BDGP.mat')['Y'].transpose()
        self.x1 = data1
        self.x2 = data2
        self.y = labels

    def __len__(self):
        return self.x1.shape[0]

    def __getitem__(self, idx):
        return [torch.from_numpy(self.x1[idx]), torch.from_numpy(
           self.x2[idx])], torch.from_numpy(self.y[idx]), torch.from_numpy(np.array(idx)).long()

class Fashion(Dataset):
    def __init__(self, path):
        self.Y = scipy.io.loadmat(path + 'Fashion.mat')['Y'].astype(np.int32).reshape(10000,)
        self.V1 = scipy.io.loadmat(path + 'Fashion.mat')['X1'].astype(np.float32)
        self.V2 = scipy.io.loadmat(path + 'Fashion.mat')['X2'].astype(np.float32)
        self.V3 = scipy.io.loadmat(path + 'Fashion.mat')['X3'].astype(np.float32)

    def __len__(self):
        return 10000

    def __getitem__(self, idx):

        x1 = self.V1[idx].reshape(784)
        x2 = self.V2[idx].reshape(784)
        x3 = self.V3[idx].reshape(784)

        return [torch.from_numpy(x1), torch.from_numpy(x2), torch.from_numpy(x3)], self.Y[idx], torch.from_numpy(np.array(idx)).long()

class Caltech(Dataset):
    def __init__(self, path, view):
        data = scipy.io.loadmat(path)
        scaler = MinMaxScaler()
        self.view1 = scaler.fit_transform(data['X1'].astype(np.float32))
        self.view2 = scaler.fit_transform(data['X2'].astype(np.float32))
        self.view3 = scaler.fit_transform(data['X3'].astype(np.float32))
        self.view4 = scaler.fit_transform(data['X4'].astype(np.float32))
        self.view5 = scaler.fit_transform(data['X5'].astype(np.float32))
        self.labels = scipy.io.loadmat(path)['Y'].transpose()
        self.view = view

    def __len__(self):
        return 1400

    def __getitem__(self, idx):
        if self.view == 2:
            return [torch.from_numpy(
                self.view1[idx]), torch.from_numpy(self.view2[idx])], torch.from_numpy(self.labels[idx]), torch.from_numpy(np.array(idx)).long()
        if self.view == 3:
            return [torch.from_numpy(self.view1[idx]), torch.from_numpy(
                self.view2[idx]), torch.from_numpy(self.view5[idx])], torch.from_numpy(self.labels[idx]), torch.from_numpy(np.array(idx)).long()
        if self.view == 4:
            return [torch.from_numpy(self.view1[idx]), torch.from_numpy(self.view2[idx]), torch.from_numpy(
                self.view5[idx]), torch.from_numpy(self.view4[idx])], torch.from_numpy(self.labels[idx]), torch.from_numpy(np.array(idx)).long()
        if self.view == 5:
            return [torch.from_numpy(self.view1[idx]), torch.from_numpy(
                self.view2[idx]), torch.from_numpy(self.view5[idx]), torch.from_numpy(
                self.view4[idx]), torch.from_numpy(self.view3[idx])], torch.from_numpy(self.labels[idx]), torch.from_numpy(np.array(idx)).long()

class Leaves100(Dataset):
    def __init__(self, path):
        # 加载 100leaves 数据集的 3 个视图数据
        data1 = scipy.io.loadmat(path + '100Leaves.mat')['X1'].astype(np.float32)
        data2 = scipy.io.loadmat(path + '100Leaves.mat')['X2'].astype(np.float32)
        data3 = scipy.io.loadmat(path + '100Leaves.mat')['X3'].astype(np.float32)

        # 加载标签数据
        labels = scipy.io.loadmat(path + '100Leaves.mat')['Y'].transpose()

        # 将数据存储为类的属性
        self.x1 = data1
        self.x2 = data2
        self.x3 = data3
        self.y = labels

    def __len__(self):
        # 返回数据集的样本数
        return self.x1.shape[0]

    def __getitem__(self, idx):
        # 返回指定索引的样本（包括 3 个视图的数据和对应的标签）
        return [torch.from_numpy(self.x1[idx]), torch.from_numpy(self.x2[idx]), torch.from_numpy(self.x3[idx])], \
            torch.from_numpy(self.y[idx]), torch.from_numpy(np.array(idx)).long()

class Cora(Dataset):
    def __init__(self, path):
        # 加载 Cora 数据集的多个视图数据
        data1 = scipy.io.loadmat(path + 'Cora.mat')['X1'].astype(np.float32)
        data2 = scipy.io.loadmat(path + 'Cora.mat')['X2'].astype(np.float32)
        data3 = scipy.io.loadmat(path + 'Cora.mat')['X3'].astype(np.float32)
        # 加载标签数据
        labels = scipy.io.loadmat(path + 'Cora.mat')['Y'].transpose()

        # 将数据存储为类的属性
        self.x1 = data1
        self.x2 = data2
        self.x3 = data3
        self.y = labels

    def __len__(self):
        # 返回数据集的样本数
        return self.x1.shape[0]

    def __getitem__(self, idx):
        # 返回指定索引的样本（包括 3 个视图的数据和对应的标签）
        return [torch.from_numpy(self.x1[idx]), torch.from_numpy(self.x2[idx]), torch.from_numpy(self.x3[idx])], \
            torch.from_numpy(self.y[idx]), torch.from_numpy(np.array(idx)).long()

def load_data(dataset):
    if dataset == "BDGP":
        dataset = BDGP('./data/')
        dims = [1750, 79]
        view = 2
        data_size = 2500
        class_num = 5
    elif dataset == "Cora":
        dataset = Cora('./data/')
        dims = [2708,1433,2706]
        view = 3
        data_size =2708
        class_num = 7

    elif dataset == "100leaves":
        dataset = Leaves100('./data/')
        dims = [64, 64, 64]  # 3 个视图的维度均为64
        view = 3  # 视图数为3
        data_size = 1600  # 数据大小为1600
        class_num = 100  # 类别数为100

    elif dataset == "Fashion":
        dataset = Fashion('./data/')
        dims = [784, 784, 784]
        view = 3
        data_size = 10000
        class_num = 10
    elif dataset == "Caltech-5V":
        dataset = Caltech('data/Caltech-5V.mat', view=5)
        dims = [40, 254, 928, 512, 1984]
        view = 5
        data_size = 1400
        class_num = 7

    else:
        raise NotImplementedError
    return dataset, dims, view, data_size, class_num
