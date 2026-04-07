# model.py
import torch
import torch.nn as nn
import torchvision.models as models

# ─────────────────────────────────────────
# Model 1: Your Custom CNN
# ─────────────────────────────────────────
class FaceMaskCNN(nn.Module):
    def __init__(self):
        super(FaceMaskCNN, self).__init__()
        self.conv1   = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.pool    = nn.MaxPool2d(2, 2)
        self.conv2   = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.fc1     = nn.Linear(64 * 32 * 32, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2     = nn.Linear(128, 3)

    def forward(self, x):
        import torch.nn.functional as F
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 64 * 32 * 32)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


# ─────────────────────────────────────────
# Model 2: MobileNetV2 (Transfer Learning)
# ─────────────────────────────────────────
def build_mobilenet():
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, 3)
    return model


# ─────────────────────────────────────────
# Load both models at startup
# ─────────────────────────────────────────
def load_all_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load custom CNN
    cnn = FaceMaskCNN().to(device)
    cnn.load_state_dict(
        torch.load("face_mask_model.pth", map_location=device)
    )
    cnn.eval()
    print("✅ Custom CNN loaded!")

    # Load MobileNetV2
    mobilenet = build_mobilenet().to(device)
    mobilenet.load_state_dict(
        torch.load("pre_trained_model.pth", map_location=device)
    )
    mobilenet.eval()
    print("✅ MobileNetV2 loaded!")

    return cnn, mobilenet, device