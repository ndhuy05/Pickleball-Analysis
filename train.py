from ultralytics import YOLO
import csv
import os

# Load YOLO11x model
model = YOLO('yolo11x.pt')

# Train the model
results = model.train(
    data='PickleballDataset/data.yaml',
    epochs=500,
    imgsz=640,
    batch=16,
    name='pickleball_yolo11x',
    device=0  # Use GPU 0, change to 'cpu' if no GPU
)

# Save results to CSV
csv_file = 'training_results.csv'
results_csv = f'runs/detect/pickleball_yolo11x/results.csv'

if os.path.exists(results_csv):
    # Read the results
    with open(results_csv, 'r') as f:
        lines = f.readlines()
    
    # Find the best epoch (lowest validation loss or highest mAP)
    header = lines[0]
    data_lines = lines[1:]
    
    # Write to new CSV with best result at the end
    with open(csv_file, 'w', newline='') as f:
        f.write(header)
        for line in data_lines:
            f.write(line)
        # Add best result as last line
        best_model_path = f'runs/detect/pickleball_yolo11x/weights/best.pt'
        f.write(f"\n# Best model saved at: {best_model_path}\n")
    
    print(f"Results saved to: {csv_file}")

print("Training complete!")
print(f"Best model saved at: runs/detect/pickleball_yolo11x/weights/best.pt")
