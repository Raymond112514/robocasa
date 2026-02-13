import pickle
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
)
from classifier.buffer import Buffer
from classifier.classifier import Encoder, Network, Classifier

# Load training and test data
train_data_path = "/home/raymond112514/robocasa/robomimic/all_transitions.pkl"
test_data_path = "/home/raymond112514/robocasa/robomimic/expdata/robocasa/expdata/02-04-02-03-pnpcountertocab_3000/seed_123_ds_ckpt_datasets/20260205204032/rollouts/PnPCounterToCab/all_transitions.pkl"

print("Loading training data...")
with open(train_data_path, "rb") as f:
    train_data = pickle.load(f)
print(f"Loaded {len(train_data)} training transitions")

print("Loading test data...")
with open(test_data_path, "rb") as f:
    test_data = pickle.load(f)
print(f"Loaded {len(test_data)} test transitions")

# Use first sample from training data for shape detection
data = train_data
print(f"Sample keys: {data[0]['obs'].keys()}")

# Check shapes from first sample
view1 = np.array(data[0]["obs"]["img_view1"])
view2 = np.array(data[0]["obs"]["img_view2"])
view3 = np.array(data[0]["obs"]["img_view3"])
proprio = np.array(data[0]["obs"]["prio_state"])
action = np.array(data[0]["action"])

print(f"\nShapes:")
print(f"  view1: {view1.shape}")
print(f"  view2: {view2.shape}")
print(f"  view3: {view3.shape}")
print(f"  proprio: {proprio.shape}")
print(f"  action: {action.shape}")

# Determine image shape (handle different formats)
if len(view1.shape) == 3:  # (H, W, C)
    img_shape = (view1.shape[2], view1.shape[0], view1.shape[1])
    transpose_needed = True
elif len(view1.shape) == 4:  # (B, H, W, C) or (B, C, H, W)
    if view1.shape[-1] == 3:  # (B, H, W, C)
        img_shape = (view1.shape[-1], view1.shape[1], view1.shape[2])
        transpose_needed = True
    else:  # (B, C, H, W)
        img_shape = (view1.shape[1], view1.shape[2], view1.shape[3])
        transpose_needed = False
else:
    img_shape = (3, 224, 224)  # default
    transpose_needed = False

prio_state_dim = len(proprio) if len(proprio.shape) == 1 else proprio.shape[-1]
action_dim = len(action) if len(action.shape) == 1 else action.shape[-1]

print(f"\nDetected shapes:")
print(f"  img_shape: {img_shape} (C, H, W)")
print(f"  prio_state_dim: {prio_state_dim}")
print(f"  action_dim: {action_dim}")

# Helper function to process transitions
def process_transitions(data, data_name):
    print(f"\nProcessing {len(data)} {data_name} transitions...")
    valid_transitions = []

    for i, transition in enumerate(data):
        # Skip if any image is None
        if (
            transition["obs"]["img_view1"] is None
            or transition["obs"]["img_view2"] is None
            or transition["obs"]["img_view3"] is None
        ):
            continue

        view1 = np.array(transition["obs"]["img_view1"])[-1]
        view2 = np.array(transition["obs"]["img_view2"])[-1]
        view3 = np.array(transition["obs"]["img_view3"])[-1]
        prio = np.array(transition["obs"]["prio_state"])
        act = np.array(transition["action"])
        label = np.array([transition["is_success"]])

        # Normalize images to [0, 1] if they're uint8
        if view1.dtype == np.uint8:
            view1 = view1.astype(np.float32) / 255.0
            view2 = view2.astype(np.float32) / 255.0
            view3 = view3.astype(np.float32) / 255.0

        # Handle image format conversion
        if transpose_needed and len(view1.shape) == 3:
            # Convert (H, W, C) to (C, H, W)
            view1 = np.transpose(view1, (2, 0, 1))
            view2 = np.transpose(view2, (2, 0, 1))
            view3 = np.transpose(view3, (2, 0, 1))
        elif transpose_needed and len(view1.shape) == 4:
            # Convert (B, H, W, C) to (B, C, H, W)
            view1 = np.transpose(view1, (0, 3, 1, 2))
            view2 = np.transpose(view2, (0, 3, 1, 2))
            view3 = np.transpose(view3, (0, 3, 1, 2))

        # Ensure single sample format (remove batch dim if present)
        if len(view1.shape) == 4 and view1.shape[0] == 1:
            view1 = view1[0]
            view2 = view2[0]
            view3 = view3[0]
        if len(prio.shape) > 1:
            prio = prio.flatten()
        if len(act.shape) > 1:
            act = act.flatten()

        valid_transitions.append(
            {
                "view1": view1,
                "view2": view2,
                "view3": view3,
                "prio": prio,
                "act": act,
                "label": label,
            }
        )

        if (i + 1) % 1000 == 0:
            print(f"  Processed {i + 1}/{len(data)} transitions")

    print(f"Found {len(valid_transitions)} valid {data_name} transitions")
    return valid_transitions


# Process training and test data separately
train_transitions = process_transitions(train_data, "training")
test_transitions = process_transitions(test_data, "test")

print(f"\nFinal dataset sizes:")
print(f"  Train: {len(train_transitions)} transitions")
print(f"  Test: {len(test_transitions)} transitions")
print(
    f"  Train label distribution: {np.bincount([t['label'][0] for t in train_transitions])}"
)
print(
    f"  Test label distribution: {np.bincount([t['label'][0] for t in test_transitions])}"
)

# Create buffers
train_buffer = Buffer(capacity=len(train_transitions), batch_size=32)
test_buffer = Buffer(capacity=len(test_transitions), batch_size=32)

print(f"\nPopulating train buffer...")
for t in train_transitions:
    train_buffer.add(
        t["view1"], t["view2"], t["view3"], t["prio"], t["act"], t["label"]
    )

print(f"Populating test buffer...")
for t in test_transitions:
    test_buffer.add(t["view1"], t["view2"], t["view3"], t["prio"], t["act"], t["label"])

print(f"Train buffer: {train_buffer.index} transitions")
print(f"Test buffer: {test_buffer.index} transitions")

# Create model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\nUsing device: {device}")

encoder = Encoder(
    img_shape=img_shape,
    prio_state_dim=prio_state_dim,
    film_emb_dim=128,
    feature_dim=256,
    pool_class="SpatialSoftmax",
).to(device)

network = Network(
    encoder=encoder,
    action_dim=action_dim,
    hidden_dim=256,
    num_layers=2,
    lr=1e-4,
).to(device)

classifier = Classifier(
    network=network,
    lr=1e-4,
).to(device)

print("\nModel created:")
print(f"  Encoder: {encoder}")
print(f"  Network: {network}")
print(f"  Classifier: {classifier}")

# Prepare test data for evaluation (only need to do this once)
view1_arr = np.array(test_buffer.view1[: test_buffer.index])
view2_arr = np.array(test_buffer.view2[: test_buffer.index])
view3_arr = np.array(test_buffer.view3[: test_buffer.index])
prio_arr = np.array(test_buffer.prio_state[: test_buffer.index])
action_arr = np.array(test_buffer.action[: test_buffer.index])
label_arr = np.array(test_buffer.label[: test_buffer.index])

# Training loop
num_epochs = 10
steps_per_epoch = 100
print(
    f"\nStarting training for {num_epochs} epochs, {steps_per_epoch} steps per epoch..."
)

for epoch in range(num_epochs):
    # Training phase
    classifier.train()
    epoch_losses = []
    for step in range(steps_per_epoch):
        batch = train_buffer.sample(batch_size=32)
        if batch is None:
            print("Buffer is empty, skipping step")
            continue

        # Convert to tensors
        view1_t = torch.FloatTensor(batch["view1"]).to(device)
        view2_t = torch.FloatTensor(batch["view2"]).to(device)
        view3_t = torch.FloatTensor(batch["view3"]).to(device)
        prio_t = torch.FloatTensor(batch["prio_state"]).to(device)
        action_t = torch.FloatTensor(batch["action"]).to(device)
        label_t = torch.FloatTensor(batch["label"]).to(device)

        # Update
        loss = classifier.update(view1_t, view2_t, view3_t, prio_t, action_t, label_t)
        epoch_losses.append(loss)

    avg_loss = np.mean(epoch_losses) if epoch_losses else 0.0

    # Evaluate on test set
    classifier.eval()
    all_predictions = []
    all_probs = []
    all_labels = []

    # Evaluate in batches
    test_batch_size = 32
    num_test_batches = (test_buffer.index + test_batch_size - 1) // test_batch_size

    with torch.no_grad():
        for batch_idx in range(num_test_batches):
            start_idx = batch_idx * test_batch_size
            end_idx = min((batch_idx + 1) * test_batch_size, test_buffer.index)

            if start_idx >= test_buffer.index:
                break

            view1_t = torch.FloatTensor(view1_arr[start_idx:end_idx]).to(device)
            view2_t = torch.FloatTensor(view2_arr[start_idx:end_idx]).to(device)
            view3_t = torch.FloatTensor(view3_arr[start_idx:end_idx]).to(device)
            prio_t = torch.FloatTensor(prio_arr[start_idx:end_idx]).to(device)
            action_t = torch.FloatTensor(action_arr[start_idx:end_idx]).to(device)
            label_t = torch.FloatTensor(label_arr[start_idx:end_idx]).to(device)

            # Get predictions
            logits = classifier.forward(view1_t, view2_t, view3_t, prio_t, action_t)
            probs = torch.sigmoid(logits)
            predictions = (probs > 0.5).float().cpu().numpy()
            prob_values = (
                probs.squeeze(-1).cpu().numpy()
                if len(probs.shape) > 1
                else probs.cpu().numpy()
            )
            labels = (
                label_t.squeeze(-1).cpu().numpy()
                if len(label_t.shape) > 1
                else label_t.cpu().numpy()
            )

            all_predictions.extend(predictions)
            all_probs.extend(prob_values)
            all_labels.extend(labels)

    # Calculate metrics
    all_predictions = np.array(all_predictions)
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    # Basic metrics
    accuracy = np.mean(all_predictions == all_labels)
    precision = precision_score(all_labels, all_predictions, zero_division=0)
    recall = recall_score(all_labels, all_predictions, zero_division=0)
    f1 = f1_score(all_labels, all_predictions, zero_division=0)

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_predictions)
    if cm.size == 4:
        tn, fp, fn, tp = cm.ravel()
    elif cm.size == 1:
        # Only one class present
        if all_labels[0] == 0:
            tn, fp, fn, tp = (cm[0, 0], 0, 0, 0)
        else:
            tn, fp, fn, tp = (0, 0, 0, cm[0, 0])
    else:
        tn, fp, fn, tp = (0, 0, 0, 0)

    # ROC-AUC (only if we have both classes in labels)
    try:
        roc_auc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        roc_auc = np.nan  # Can't compute if only one class present

    print(f"Epoch {epoch + 1}/{num_epochs}, Average Loss: {avg_loss:.4f}")
    print(f"  Test Metrics:")
    print(f"    Accuracy:  {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"    Precision: {precision:.4f}")
    print(f"    Recall:    {recall:.4f}")
    print(f"    F1-Score:  {f1:.4f}")
    print(
        f"    ROC-AUC:   {roc_auc:.4f}"
        if not np.isnan(roc_auc)
        else "    ROC-AUC:   N/A (only one class)"
    )
    print(f"    Confusion Matrix:")
    print(f"      TN: {tn:5d}  FP: {fp:5d}")
    print(f"      FN: {fn:5d}  TP: {tp:5d}")

print("\nTraining complete!")
