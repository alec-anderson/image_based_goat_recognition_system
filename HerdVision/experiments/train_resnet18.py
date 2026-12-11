"""Experimental ResNet18 goat classifier; no validated accuracy is claimed."""
import argparse
import multiprocessing
from pathlib import Path
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True,help="Folder with train/<goat-id> and val/<goat-id>")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--epochs",type=int,default=25)
    p.add_argument("--workers",type=int,default=0)
    args=p.parse_args()
    import os
    import copy
    import torch
    import torch.nn as nn
    import torch.optim as optim

    from torchvision import datasets, transforms
    from torchvision.models import resnet18, ResNet18_Weights
    from torch.utils.data import DataLoader


    # --------------------------------------------------
    # SETTINGS
    # --------------------------------------------------

    DATA_DIR = str(args.data)
    MODEL_PATH = str(args.output)

    BATCH_SIZE = 32
    NUM_EPOCHS = args.epochs
    LEARNING_RATE = 1e-4

    DEVICE = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {DEVICE}")


    # --------------------------------------------------
    # IMAGE TRANSFORMS
    # --------------------------------------------------

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),

        transforms.RandomHorizontalFlip(p=0.5),

        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.15
        ),

        transforms.RandomRotation(10),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


    # --------------------------------------------------
    # DATASETS
    # --------------------------------------------------

    train_dataset = datasets.ImageFolder(
        os.path.join(DATA_DIR, "train"),
        transform=train_transform
    )

    val_dataset = datasets.ImageFolder(
        os.path.join(DATA_DIR, "val"),
        transform=eval_transform
    )


    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True
    )


    class_names = train_dataset.classes
    num_classes = len(class_names)

    print("Classes:", class_names)
    print("Number of classes:", num_classes)
    print("Training images:", len(train_dataset))
    print("Validation images:", len(val_dataset))


    # --------------------------------------------------
    # MODEL
    # --------------------------------------------------

    weights = ResNet18_Weights.DEFAULT

    model = resnet18(weights=weights)

    model.fc = nn.Linear(
        model.fc.in_features,
        num_classes
    )

    model = model.to(DEVICE)


    # --------------------------------------------------
    # LOSS + OPTIMIZER
    # --------------------------------------------------

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )


    # --------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------

    best_val_accuracy = 0.0
    best_model_weights = copy.deepcopy(model.state_dict())


    for epoch in range(NUM_EPOCHS):

        print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS}")

        # -----------------------------
        # TRAIN
        # -----------------------------

        model.train()

        running_loss = 0.0
        running_correct = 0

        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            running_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            running_correct += (
                predictions == labels
            ).sum().item()


        train_loss = running_loss / len(train_dataset)

        train_accuracy = (
            running_correct / len(train_dataset)
        )


        # -----------------------------
        # VALIDATE
        # -----------------------------

        model.eval()

        val_correct = 0
        val_loss = 0.0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(images)

                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)

                predictions = outputs.argmax(dim=1)

                val_correct += (
                    predictions == labels
                ).sum().item()


        val_loss /= len(val_dataset)

        val_accuracy = (
            val_correct / len(val_dataset)
        )


        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.4f}"
        )

        print(
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.4f}"
        )


        # -----------------------------
        # SAVE BEST MODEL
        # -----------------------------

        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy

            best_model_weights = copy.deepcopy(
                model.state_dict()
            )

            print(
                f"New best model: "
                f"{best_val_accuracy:.4f}"
            )


    # --------------------------------------------------
    # SAVE MODEL
    # --------------------------------------------------

    args.output.parent.mkdir(parents=True,exist_ok=True)

    model.load_state_dict(best_model_weights)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "classes": class_names
        },
        MODEL_PATH
    )

    print("\nTraining complete.")
    print(f"Best validation accuracy: {best_val_accuracy:.4f}")
    print(f"Saved model to: {MODEL_PATH}")

if __name__=="__main__":
    multiprocessing.freeze_support()
    main()
