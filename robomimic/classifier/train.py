from classifier import Classifier
from buffer import LabelBuffer
import pickle
import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

classifier = Classifier(obs_dim=220, action_dim=12)
data_buffer = LabelBuffer(obs_dim=220, act_dim=12)
val_data_buffer = LabelBuffer(obs_dim=220, act_dim=12)
data_path = "/home/raymond112514/robocasa/robomimic/train_rollouts.pkl"
val_data_path = "/home/raymond112514/robocasa/robomimic/val_rollouts.pkl"

with open(data_path, "rb") as f:
    data = pickle.load(f)
    success_transitions = data["success_transitions"]
    failed_transitions = data["failed_transitions"]

    for transition in success_transitions:
        obs = transition["obs"]
        action = transition["action"]
        label = 1
        data_buffer.add(obs, action, label)
    for transition in failed_transitions:
        obs = transition["obs"]
        action = transition["action"]
        label = 0
        data_buffer.add(obs, action, label)

with open(val_data_path, "rb") as f:
    data = pickle.load(f)
    success_transitions = data["success_transitions"]
    failed_transitions = data["failed_transitions"]
    for transition in success_transitions:
        obs = transition["obs"]
        action = transition["action"]
        label = 1
        val_data_buffer.add(obs, action, label)
    for transition in failed_transitions:
        obs = transition["obs"]
        action = transition["action"]
        label = 0
        val_data_buffer.add(obs, action, label)


def evaluate(classifier, val_buffer, batch_size=512):
    """Evaluate classifier on validation data and compute metrics."""
    classifier.eval()

    # Get all validation data
    val_size = val_buffer.size
    if val_size == 0:
        return None

    all_logits = []
    all_labels = []

    with torch.no_grad():
        for start_idx in range(0, val_size, batch_size):
            end_idx = min(start_idx + batch_size, val_size)
            indices = np.arange(start_idx, end_idx)

            val_obs = torch.from_numpy(val_buffer.obs[indices]).float()
            val_action = torch.from_numpy(val_buffer.action[indices]).float()
            val_labels_batch = val_buffer.label[indices]

            logits_batch = (
                classifier.forward(val_obs, val_action).squeeze(-1).cpu().numpy()
            )

            all_logits.append(logits_batch)
            all_labels.append(val_labels_batch)

        logits = np.concatenate(all_logits)
        val_labels = np.concatenate(all_labels)

        probs = 1 / (1 + np.exp(-logits))
        predictions = (probs >= 0.5).astype(int)

        accuracy = accuracy_score(val_labels, predictions)
        precision = precision_score(val_labels, predictions, zero_division=0)
        recall = recall_score(val_labels, predictions, zero_division=0)
        f1 = f1_score(val_labels, predictions, zero_division=0)
        try:
            auc = roc_auc_score(val_labels, probs)
        except ValueError:
            auc = 0.0

    classifier.train()

    return {
        "logits": logits,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc,
    }


for step in range(5000):
    obs, action, label = data_buffer.sample(128)
    obs = torch.from_numpy(obs).float()
    action = torch.from_numpy(action).float()
    label = torch.from_numpy(label).float()
    loss = classifier.update(obs, action, label)
    if step % 100 == 0:
        print(f"Step {step}, Loss: {loss}")
        # Run evaluation
        eval_results = evaluate(classifier, val_data_buffer)
        if eval_results is not None:
            print(
                f"  Evaluation - Accuracy (Success Rate): {eval_results['accuracy']:.4f}, "
                f"Precision: {eval_results['precision']:.4f}, "
                f"Recall: {eval_results['recall']:.4f}, "
                f"F1: {eval_results['f1']:.4f}, "
                f"AUC: {eval_results['auc']:.4f}"
            )
            print(
                f"  Logits - Mean: {eval_results['logits'].mean():.4f}, "
                f"Std: {eval_results['logits'].std():.4f}, "
                f"Min: {eval_results['logits'].min():.4f}, "
                f"Max: {eval_results['logits'].max():.4f}"
            )
