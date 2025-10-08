import torch
import torchvision
import torchvision.transforms as transforms
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import accuracy_score, matthews_corrcoef, roc_auc_score, precision_recall_fscore_support
import numpy as np
# import matplotlib.pyplot as plt # Removed as it's not used in this version

# -----------------------------
# 1. Load and Transform CIFAR-10
# -----------------------------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

batch_size = 4

print("Downloading CIFAR-10 datasets...")
trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)

testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2)

classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')


# -----------------------------
# 2. Define the CNN model
# -----------------------------
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


# -----------------------------
# 3. Train the network
# -----------------------------
# Set device to CUDA if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net = Net().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(net.parameters(), lr=0.001, momentum=0.9)

print(f"\nTraining on {device} for 2 epochs...")
for epoch in range(2):
    running_loss = 0.0
    for i, data in enumerate(trainloader, 0):
        # Move data to the selected device
        inputs, labels = data[0].to(device), data[1].to(device)

        optimizer.zero_grad()
        outputs = net(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        if i % 2000 == 1999:
            print(f'[{epoch + 1}, {i + 1:5d}] loss: {running_loss / 2000:.3f}')
            running_loss = 0.0

print('Finished Training. Saving model...')

PATH = './cifar_net.pth'
torch.save(net.state_dict(), PATH)

# Explicitly delete net to free resources before loading the test copy
del net
if device.type == 'cuda':
    torch.cuda.empty_cache()

# -----------------------------
# 4. Evaluate the network and collect data
# -----------------------------
# Load model back to the current device
net = Net().to(device)
net.load_state_dict(torch.load(PATH, map_location=device))
net.eval() # Set model to evaluation mode

y_true = []
y_pred = []
y_scores = []

print("\nStarting full test set evaluation...")
with torch.no_grad():
    for data in testloader:
        # Move data to the selected device
        images, labels = data[0].to(device), data[1].to(device)
        outputs = net(images)
        probs = F.softmax(outputs, dim=1)
        _, predicted = torch.max(probs, 1)

        # Collect results, moving tensors back to CPU for numpy/sklearn
        y_true.extend(labels.cpu().numpy())
        y_pred.extend(predicted.cpu().numpy())
        y_scores.extend(probs.cpu().numpy())

# Convert lists to NumPy arrays
y_true = np.array(y_true)
y_pred = np.array(y_pred)
y_scores = np.array(y_scores)

# -----------------------------
# 5. Compute and Print Metrics
# -----------------------------
# Calculate Precision, Recall, F1 Score (using 'weighted' average)
precision, recall, f1, _ = precision_recall_fscore_support(
    y_true, y_pred, average='weighted', zero_division=0)

# Calculate Accuracy
accuracy = accuracy_score(y_true, y_pred)

# Calculate MCC Score
mcc = matthews_corrcoef(y_true, y_pred)

# Calculate AUC Score (Multi-class One-vs-Rest (OvR) with 'weighted' average)
try:
    auc = roc_auc_score(y_true, y_scores, average='weighted', multi_class='ovr')
except ValueError:
    auc = float('nan') # Set to NaN if calculation fails (e.g., due to extreme class skew)

print("\n" + "="*50)
print("      COMPREHENSIVE CLASSIFICATION REPORT")
print("="*50)
print(f"1. ACCURACY SCORE (AC):  {accuracy * 100:.2f} %") # Kept as percentage for clarity
print(f"2. PRECISION (Weighted): {precision:.4f}")
print(f"3. RECALL (Weighted):    {recall:.4f}")
print(f"4. F1 SCORE (Weighted):  {f1:.4f}")
print(f"5. AUC SCORE (OvR):      {auc:.4f}" if not np.isnan(auc) else f"5. AUC SCORE (OvR):      N/A (Error in calculation)")
print(f"6. MCC SCORE:            {mcc:.4f}")
print("="*50)

# -----------------------------
# 6. Per-Class Accuracy
# -----------------------------
correct_pred = {classname: 0 for classname in classes}
total_pred = {classname: 0 for classname in classes}

for label, prediction in zip(y_true, y_pred):
    classname = classes[label]
    if label == prediction:
        correct_pred[classname] += 1
    total_pred[classname] += 1

print("\n--- Per-Class Accuracy ---")
for classname, correct_count in correct_pred.items():
    if total_pred[classname] > 0:
        class_accuracy = 100 * float(correct_count) / total_pred[classname]
        print(f'Accuracy for {classname:5s}: {class_accuracy:.1f} %')
    else:
        print(f'Accuracy for {classname:5s}: No samples tested.')