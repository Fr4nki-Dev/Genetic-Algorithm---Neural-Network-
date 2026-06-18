import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# !Dataset
# *NOTE - Normalisation has already been applied; train set is shuffled whilst validation set is not.
# !Input image size: B x 28 × 28 × 1
train_set = torchvision.datasets.FashionMNIST(
    root=".", train=True, download=True, transform=transforms.ToTensor())
validation_set = torchvision.datasets.FashionMNIST(
    root=".", train=False, download=True, transform=transforms.ToTensor())
train_loader = torch.utils.data.DataLoader(
    train_set, batch_size=32, shuffle=True)
validation_loader = torch.utils.data.DataLoader(
    validation_set, batch_size=32, shuffle=False)

# Fix the seed to be able to get the same randomness across runs and
# hence reproducible outcomes
torch.manual_seed(0)


# !Xavier weights
def start_weights(layer):
    # !THROWS ERROR IF THERE IS NO WEIGHTS FOR THE LAYER. Check if convolutional or fully connected layer to apply the weights
    if isinstance(layer, nn.Conv2d) or isinstance(layer, nn.Linear):

        nn.init.xavier_uniform_(layer.weight)


class myCNN(nn.Module):
    def __init__(self):
        super().__init__()
        #! Input layer
        # *NOTE -  (b) Convolutional layer 1
        self.convolutional_layer1 = nn.Conv2d(
            in_channels=1, out_channels=32, kernel_size=5, stride=1)
        # ^relu1
        self.relu1 = nn.ReLU()

        #! Middle layers
        # *NOTE -  (c) Max pooling layer 1
        self.max_pooling_layer1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # *NOTE -  (d) Convolutional layer 2
        self.convolutional_layer2 = nn.Conv2d(
            in_channels=32, out_channels=64, kernel_size=5, stride=1)
        # ^ relu2
        self.relu2 = nn.ReLU()

        # *NOTE -  (e) Max pooling layer 2
        self.max_pooling_layer2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # *NOTE -  (f) FC layer 1
        self.fc1 = nn.Linear(in_features=64 * 4 * 4, out_features=1024)
        # ^ relu3
        self.relu3 = nn.ReLU()

        # *NOTE -  (g) FC layer 2
        self.fc2 = nn.Linear(in_features=1024, out_features=256)
        # ^ relu 4
        self.relu4 = nn.ReLU()

        #! Output layer
        # *NOTE -  (h) Output layer
        self.output_layer = nn.Linear(in_features=256, out_features=10)

    def forward(self, x):
        #! Forward pass
        # *NOTE -  Convolutional layer 1
        convo1_output = self.convolutional_layer1(
            x)
        # ^ relu
        relu1_output = self.relu1(convo1_output)

        # *NOTE - Max pooling layer 1
        pooled1_output = self.max_pooling_layer1(
            relu1_output)

        # *NOTE - Convolutional layer 2
        conv2_output = self.convolutional_layer2(
            pooled1_output)
        # ^ relu
        relu2_output = self.relu2(conv2_output)

        # *NOTE - Max pooling layer 2
        pooled_layer2 = self.max_pooling_layer2(
            relu2_output)

        # *NOTE - FLATTEN for FC layers
        #! Flatten only once btw
        flattened = pooled_layer2.view(pooled_layer2.size(0), -1)

        # *NOTE - FC layer 1
        fc1_output = self.fc1(flattened)
        # ^ relu
        relu3_output = self.relu3(fc1_output)

        # *NOTE - FC layer 2
        fc2_output = self.fc2(relu3_output)
        # ^ relu
        relu4_output = self.relu4(fc2_output)

        # *NOTE - Output layer
        output = self.output_layer(relu4_output)

        return output


#! GPU
device = torch.device('cuda')


def train_model():
    #! GPU
    model = myCNN().to(device)
    #! .apply requires a FUNCTION to pass through as a parameter. Applies Xavier for weights.
    model.apply(fn=start_weights)

    #! GPU - for CEL loss function
    criterion = nn.CrossEntropyLoss().to(device)
    #! For SGD, LR = 0.1
    optimizer = optim.SGD(model.parameters(), lr=0.1)
    #! For 30 epochs
    iterations = 30

    train_loss_list, validation_loss_list = [], []
    train_accuracy_list, validation_accurracy_list = [], []

    for iter in range(iterations):

        train_loss_sum, correct, sample_size = 0.0, 0.0, 0.0
        # ^ Set to training mode
        model.train()
        # *SECTION - Training
        for images, labels in train_loader:

            #! GPU
            images, labels = images.to(device), labels.to(device)
            # *NOTE - MUST clear data from last run for backward pass
            optimizer.zero_grad()
            # *NOTE - Also includes forward pass when passing images to model
            # *NOTE - torch.Size([32, 10]) (batch size = 32, no. of classes = 10) (row = input image, column = scores for each class)
            outputs = model(images)
            # print(outputs.shape)

            # *NOTE - Get loss
            loss = criterion(outputs, labels)

            # *NOTE - Backward pass + update weights
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item()
            # *NOTE - Run output.max() on dim=1 to run on each ROW (per image)
            values, predicted = outputs.max(dim=1)

            # ^ Compare predicted + update count
            correct_count = predicted.eq(labels).sum().item()
            correct = correct + correct_count

            # ^ Update number of samples done so far
            label_size = labels.size(0)
            sample_size = sample_size + label_size

        # *SECTION - Calc accuracy = correct/total
        train_loss = train_loss_sum / len(train_loader)
        train_accuracy = correct / sample_size

        train_loss_list.append(train_loss)
        train_accuracy_list.append(train_accuracy)

        # *SECTION - Validation
        # ^ So that it shouldn't change the weights
        model.eval()
        validation_loss_sum, correct, sample_size = 0.0, 0, 0
        # ^ Don't track gradients for validation or update the weights here
        with torch.no_grad():
            for images, labels in validation_loader:
                #! GPU
                images, labels = images.to(device), labels.to(device)

                # *NOTE - Also includes forward pass when passing images to model
                outputs = model(images)

                # *NOTE - Get loss
                loss = criterion(outputs, labels)
                validation_loss_sum += loss.item()
                # *NOTE - Run output.max() on dim=1 to run on each ROW (per image)
                values, predicted = outputs.max(1)

                # ^ Compare predicted + update count
                correct_count = predicted.eq(labels).sum().item()
                correct = correct + correct_count

                # ^ Update number of samples done so far
                label_size = labels.size(0)
                sample_size = sample_size + label_size

        # *SECTION - Calc accuracy = correct/total
        validation_loss_sum = validation_loss_sum / len(validation_loader)
        validation_accuracy = correct / sample_size

        validation_loss_list.append(validation_loss_sum)
        validation_accurracy_list.append(validation_accuracy)

        print(f"Iteration {iter+1}/{iterations}, Train Loss: {train_loss:.4f}, Train Accuracy: {train_accuracy:.4f}, "f"Val Loss: {validation_loss_sum:.4f}, Val Accuracy: {validation_accuracy:.4f}")

    return model, train_loss_list, train_accuracy_list, validation_loss_list,  validation_accurracy_list


#! Train
model, train_loss_list, train_accuracy_list, validation_loss_list, validation_accuracy_list = train_model()

#! Save
torch.save(obj=model.state_dict(), f="best_cnn.pth")

#*SECTION - Prints
final_train_accuracy = train_accuracy_list[-1]
final_validation_accuracy = validation_accuracy_list[-1]

avg_train_accuracy = sum(train_accuracy_list) / len(train_accuracy_list)
avg_validation_accuracy = sum(
    validation_accuracy_list) / len(validation_accuracy_list)


print("\n***********\n")
print(f"Final Train Accuracy: {final_train_accuracy:.4f}")
print(f"Final Validation Accuracy: {final_validation_accuracy:.4f}")
print(f"Average Train Accuracy: {avg_train_accuracy:.4f}")
print(f"Average Validation Accuracy: {avg_validation_accuracy:.4f}")

#!PLOTTING
epochs_range = range(1, 31)

loss_plot_file = 'cnn_loss_plot.png'
accuracy_plot_file = 'cnn_accuracy_plot.png'

# !Loss
plt.figure()
plt.plot(epochs_range, train_loss_list, label='Train Loss')
plt.plot(epochs_range, validation_loss_list, label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.title('Cross Entropy Loss over Epochs')
plt.savefig(loss_plot_file, dpi=300)
plt.show()


# !Accuracy
plt.figure()
plt.plot(epochs_range, train_accuracy_list, label='Train Accuracy')
plt.plot(epochs_range, validation_accuracy_list, label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Accuracy over Epochs')


plt.savefig(accuracy_plot_file, dpi=300)
plt.show()
