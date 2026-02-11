from src.models.model_mobilenet import DeepfakeMobileNet
from src.models.model_resnet import DeepfakeResNet
from src.models.model_efficientnet import DeepfakeEfficientNet

from src.train_and_compare import train_and_evaluate

if __name__ == "__main__":
    train_and_evaluate(DeepfakeMobileNet(), "MobileNet")
    train_and_evaluate(DeepfakeResNet(), "ResNet")
    train_and_evaluate(DeepfakeEfficientNet(), "EfficientNet")
