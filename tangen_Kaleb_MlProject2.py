import os, random, itertools # os to itneract with files, random to to suffule taksts and shuffling images, Finally itertools is used to create iteratinion which is important with setting up the expirment
import numpy as np # is a usful data science library for dealing with data and results
import matplotlib.pyplot as plt # used to plot the results
from PIL import Image # Python imaging library
import tifffile # Spcidalized libraries for my muiltispectral files.


# Scikit learn for preparing, running, and evlautateing models ecspecially randomForest Classifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# Deep learning library and ResNet18 modles are provided 
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# -------------------------------
# Dataset Loader
# -------------------------------
class EuroSATDataset(Dataset):
    def __init__(self, root_dir, resize=(32,32), transform=None, max_per_class=2500, multispectral=False):
        self.images, self.labels = [], []
        self.transform = transform
        self.multispectral = multispectral

        for label in os.listdir(root_dir):
            class_dir = os.path.join(root_dir, label)
            if os.path.isdir(class_dir):
                files = [f for f in os.listdir(class_dir) if f.lower().endswith((".jpg",".jpeg",".png",".tif"))]
                random.shuffle(files)
                for fname in files[:max_per_class]:
                    path = os.path.join(class_dir, fname)
                    if fname.lower().endswith(".tif") and self.multispectral:
                        img = tifffile.imread(path)   # shape (H, W, 13)
                        # resize each band individually
                        bands = []
                        for b in range(img.shape[2]):
                            band = Image.fromarray(img[:,:,b]).resize(resize)
                            bands.append(np.array(band))
                        img = np.stack(bands, axis=2)  # (H, W, 13)
                    else:
                        img = Image.open(path).convert("RGB").resize(resize)
                        img = np.array(img)
                    self.images.append(img)
                    self.labels.append(label)

        self.le = LabelEncoder()
        self.labels = self.le.fit_transform(self.labels)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx]
        if self.multispectral:
            # convert to tensor with 13 channels
            img = torch.tensor(img, dtype=torch.float32).permute(2,0,1) / 255.0
        else:
            if self.transform:
                img = self.transform(Image.fromarray(img))
        label = self.labels[idx]
        return img, label

# -------------------------------
# CNN Model
# -------------------------------
class SimpleCNN(nn.Module):
    def __init__(self, num_classes, deeper=False, activation="relu", dropout=False, in_channels=3):
        super(SimpleCNN, self).__init__()
        # Store chosen activation function type and dropout flag
        self.activation = activation
        self.dropout = dropout

        # First convolutional layers
        self.conv1 = nn.Conv2d(in_channels, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1) if deeper else None
        self.pool = nn.MaxPool2d(2,2)

        # Compute input size for the first fully connected layer depending on depth
        # If deeper=True, after 3 conv+pool layers → 64 feature maps of size 4x4
        # Else, after 2 conv+pool layers → 32 feature maps of size 8x8
        fc_in = 64*4*4 if deeper else 32*8*8

        #Connected Layers
        self.fc1 = nn.Linear(fc_in, 64)
        self.fc2 = nn.Linear(64, num_classes)

    def act(self, x):
        # Apply chosen activation function (ReLU or GELU)
        return F.relu(x) if self.activation=="relu" else F.gelu(x)

    def forward(self, x):
        x = self.pool(self.act(self.conv1(x)))
        x = self.pool(self.act(self.conv2(x)))
        if self.conv3:
            x = self.pool(self.act(self.conv3(x)))
        x = x.view(x.size(0), -1)
        x = self.act(self.fc1(x))
        if self.dropout:
            x = F.dropout(x, p=0.5)
        return self.fc2(x)

# Name: get_resnet
# Purpose: Build a ResNet18 model adjusted for RGB (3 channels) or MS (13 channels).
# Inputs :
#   - num_classes (int): number of output classes
#   - in_channels (int): number of input channels (3 for RGB, 13 for MS)
# Output:
#   - model (torch.nn.Module): ResNet18 instance ready for training

def get_resnet(num_classes, in_channels=3):
    model = models.resnet18(weights=None)
    if in_channels != 3:
        model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

# -------------------------------
# Tree Model
# -------------------------------
# Name: run_rf
# Purpose: Train and evaluate a RandomForest classifier on flattened image data.
# Inputs :
#   - X_train (ndarray): training features
#   - y_train (ndarray): training labels
#   - X_test (ndarray): test features
#   - y_test (ndarray): test labels
# Output:
#   - dict: accuracy and macro F1 score of the RandomForest model
def run_rf(X_train, y_train, X_test, y_test):
    rf = RandomForestClassifier(n_estimators=50, random_state=42)
    rf.fit(X_train, y_train)
    return {
        "acc": accuracy_score(y_test, rf.predict(X_test)),
        "f1": f1_score(y_test, rf.predict(X_test), average="macro")
    }
# Name: run_experiment
# Purpose: Train and evaluate CNN, ResNet, and RandomForest on either RGB or MS dataset.
# Inputs :
#   - config (dict): experiment configuration (input_version, cnn_arch, activation, regularization, batch_size, epochs)
#   - rgb_dir (str): path to RGB dataset
#   - ms_dir (str): path to MS dataset
# Output:
#   - dict: accuracy and F1 results for CNN, ResNet18, and RandomForest

def run_experiment(config, rgb_dir="rgb", ms_dir="ms"):
    data_dir = rgb_dir if config["input_version"]=="rgb" else ms_dir
    transform = transforms.ToTensor()
    multispectral = (config["input_version"]=="ms")
    dataset = EuroSATDataset(data_dir, transform=transform, max_per_class=100, multispectral=multispectral)

    if len(dataset) == 0:
        print(f"⚠️ No images found in {data_dir}, skipping config")
        return {"CNN":{"acc":0,"f1":0},"ResNet18":{"acc":0,"f1":0},"RandomForest":{"acc":0,"f1":0}}

    num_classes = len(set(dataset.labels))

    # -------------------------------
    # Split dataset into train/test
    # -------------------------------
    indices = list(range(len(dataset)))
    random.shuffle(indices)
    split = int(0.8 * len(indices))  # 80% train, 20% test
    train_idx, test_idx = indices[:split], indices[split:]

    train_subset = torch.utils.data.Subset(dataset, train_idx)
    test_subset = torch.utils.data.Subset(dataset, test_idx)

    train_loader = DataLoader(train_subset, batch_size=config["batch_size"], shuffle=True)
    test_loader = DataLoader(test_subset, batch_size=config["batch_size"], shuffle=False)

    print(f"Loaded {len(train_subset)} train and {len(test_subset)} test images from {data_dir} (multispectral={multispectral})")

    # -------------------------------
    # Tree model (RandomForest)
    # -------------------------------
    X_train = np.array([np.array(dataset.images[i]) for i in train_idx])
    y_train = dataset.labels[train_idx]
    X_train_flat = X_train.reshape(len(X_train), -1)

    X_test = np.array([np.array(dataset.images[i]) for i in test_idx])
    y_test = dataset.labels[test_idx]
    X_test_flat = X_test.reshape(len(X_test), -1)

    rf_res = run_rf(X_train_flat, y_train, X_test_flat, y_test)
    results = {"RandomForest": rf_res}

    # -------------------------------
    # CNN
    # -------------------------------
    in_channels = 13 if multispectral else 3
    cnn = SimpleCNN(num_classes,
                    deeper=(config["cnn_arch"]=="deeper"),
                    activation=config["activation"],
                    dropout=(config["regularization"]=="dropout"),
                    in_channels=in_channels)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cnn.to(device)
    optimizer = torch.optim.Adam(cnn.parameters(), lr=0.001,
                                 weight_decay=0.01 if config["regularization"]=="l2" else 0.0)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(config["epochs"]):
        cnn.train()
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = cnn(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        print(f"CNN epoch {epoch+1}/{config['epochs']} done")

    # Evaluate on test set
    cnn.eval()
    correct, total, preds, true = 0, 0, [], []
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = cnn(imgs)
            _, predicted = torch.max(outputs, 1)
            preds.extend(predicted.cpu().numpy())
            true.extend(labels.cpu().numpy())
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    results["CNN"] = {"acc": correct/total, "f1": f1_score(true, preds, average="macro")}

    # -------------------------------
    # ResNet
    # -------------------------------
    resnet = get_resnet(num_classes, in_channels=in_channels).to(device)
    optimizer = torch.optim.Adam(resnet.parameters(), lr=0.001)

    for epoch in range(config["epochs"]):
        resnet.train()
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = resnet(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        print(f"ResNet epoch {epoch+1}/{config['epochs']} done")

    # Evaluate on test set
    resnet.eval()
    correct, total, preds, true = 0, 0, [], []
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = resnet(imgs)
            _, predicted = torch.max(outputs, 1)
            preds.extend(predicted.cpu().numpy())
            true.extend(labels.cpu().numpy())
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    results["ResNet18"] = {"acc": correct/total, "f1": f1_score(true, preds, average="macro")}

    return results

# -------------------------------
# Decision Sweep
# -------------------------------
decision_space = {
    "input_version": ["rgb","ms"],
    "cnn_arch": ["baseline","deeper"],
    "activation": ["relu","gelu"],
    "regularization": ["dropout","l2"],
    "batch_size": [16],
    "epochs": [1]
}

# Name: run_all
# Purpose: Iterate through all decision configurations and run experiments.
# Inputs :
#   - None (uses global decision_space)
# Output:
#   - list of tuples: each tuple contains (config, results) for one experiment

def run_all():
    configs = [dict(zip(decision_space.keys(), cfg)) 
               for cfg in itertools.product(*decision_space.values())]
    all_results = []
    for config in configs:
        print("Running config:", config)
        res = run_experiment(config)
        all_results.append((config,res))
    return all_results

# -------------------------------
# Plot Results
# -------------------------------
# Name: plot_results
# Purpose: Visualize accuracy and F1 scores across all experiment configurations.
# Inputs :
#   - all_results (list): list of (config, results) tuples from run_all()
# Output:
#   - None

def plot_results(all_results):
    labels = []
    cnn_accs, resnet_accs, rf_accs = [], [], []
    cnn_f1s, resnet_f1s, rf_f1s = [], [], []

    for cfg, res in all_results:
        label = f"{cfg['input_version']}-{cfg['cnn_arch']}-{cfg['activation']}-{cfg['regularization']}-bs{cfg['batch_size']}-ep{cfg['epochs']}"
        labels.append(label)

        cnn_accs.append(res["CNN"]["acc"])
        cnn_f1s.append(res["CNN"]["f1"])

        resnet_accs.append(res["ResNet18"]["acc"])
        resnet_f1s.append(res["ResNet18"]["f1"])

        rf_accs.append(res["RandomForest"]["acc"])
        rf_f1s.append(res["RandomForest"]["f1"])

    x = np.arange(len(labels))
    width = 0.25

    # Accuracy plot
    plt.figure(figsize=(20,8))
    plt.bar(x - width, cnn_accs, width, label="CNN Acc")
    plt.bar(x, resnet_accs, width, label="ResNet18 Acc")
    plt.bar(x + width, rf_accs, width, label="RandomForest Acc")
    plt.xticks(x, labels, rotation=90)
    plt.ylabel("Accuracy")
    plt.title("EuroSAT Model Comparison Across Decisions (Accuracy)")
    plt.legend()
    plt.tight_layout()
    plt.show()

    # F1 plot
    plt.figure(figsize=(20,8))
    plt.bar(x - width, cnn_f1s, width, label="CNN F1")
    plt.bar(x, resnet_f1s, width, label="ResNet18 F1")
    plt.bar(x + width, rf_f1s, width, label="RandomForest F1")
    plt.xticks(x, labels, rotation=90)
    plt.ylabel("Macro F1")
    plt.title("EuroSAT Model Comparison Across Decisions (Macro F1)")
    plt.legend()
    plt.tight_layout()
    plt.show()

# -------------------------------
# Main
# -------------------------------
if __name__ == "__main__":
    all_results = run_all()
    plot_results(all_results)
