import torch
import torch.nn as nn

class CustomEmotionCNN(nn.Module):
    """
    Custom Convolutional Neural Network for Facial Emotion Recognition built from scratch.
    Accepts input tensors of shape (Batch_Size, 3, 224, 224).
    """
    def __init__(self, num_classes=3):
        super(CustomEmotionCNN, self).__init__()
        
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels=3,out_channels=32,kernel_size=3,padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,stride=2)
        )
        

        self.block2 = nn.Sequential(
            nn.Conv2d(in_channels=32,out_channels=64,kernel_size=3,padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,stride=2)
        )
        
    
        self.block3 = nn.Sequential(
                nn.Conv2d(in_channels=64,out_channels=128,kernel_size=3,padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2,stride=2)
            )
    
        self.block4 = nn.Sequential(
                nn.Conv2d(in_channels=128,out_channels=256,kernel_size=3,padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2,stride=2)
            )
        
        self.Classifier = nn.Sequential(
            nn.Linear(in_features=256*14*14,out_features=512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(in_features=512,out_features=num_classes)
        )
        

    def forward(self, x):
        """
        Forward pass defines how the data flows through the network.
        """

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)

        x = torch.flatten(x,1)

        x = self.Classifier(x)
        
        return x

# --- Testing the architecture ---
if __name__ == "__main__":
    # Create a dummy image (Batch=1, Channels=3, Height=224, Width=224)
    dummy_input = torch.randn(1, 3, 224, 224)
    
    # Initialize model
    model = CustomEmotionCNN(num_classes=3)
    
    # Forward pass
    output = model(dummy_input)
    
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}") # Should be exactly: torch.Size([1, 3])
    print("Network Architecture built and tested successfully!")