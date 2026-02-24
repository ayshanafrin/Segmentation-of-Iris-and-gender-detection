import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("output/attention_unet_epochs.csv")

# Dice & IoU
plt.figure(figsize=(8,5))
plt.plot(df["Epoch"], df["Train_Dice"], label="Train Dice")
plt.plot(df["Epoch"], df["Val_Dice"], label="Val Dice")
plt.plot(df["Epoch"], df["Train_IoU"], label="Train IoU")
plt.plot(df["Epoch"], df["Val_IoU"], label="Val IoU")
plt.xlabel("Epoch")
plt.ylabel("Score")
plt.title("Dice & IoU Over Epochs")
plt.legend()
plt.grid()
plt.savefig("output/plots/dice_iou_curve_attention.png")
plt.show()

# Loss
plt.figure(figsize=(8,5))
plt.plot(df["Epoch"], df["Train_Loss"], label="Train Loss")
plt.plot(df["Epoch"], df["Val_Loss"], label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")
plt.legend()
plt.grid()
plt.savefig("output/plots/loss_curve_from__attentioncsv.png")
plt.show()

# Accuracy
plt.figure(figsize=(8,5))
plt.plot(df["Epoch"], df["Train_Accuracy"], label="Train Accuracy")
plt.plot(df["Epoch"], df["Val_Accuracy"], label="Val Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Accuracy Over Epochs")
plt.legend()
plt.grid()
plt.savefig("output/plots/accuracy_curve_attention"
".png")
plt.show()