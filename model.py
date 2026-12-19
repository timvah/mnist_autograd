
import random
from pathlib import Path

from inspect_mnist import downsample, load_idx_images, load_idx_labels
from micrograd.engine import Value
from micrograd.nn import Layer, MLP, Neuron

ARCHIVE_DIR = Path(__file__).parent / "archive"

###SLOPPED CODE STARTS HERE
def preprocess_image(image: list[list[int]]) -> list[float]:
    """Downsample a 28x28 image to 14x14, flatten to 196 floats, and scale to [-0.5, 0.5]."""
    grid_14x14 = downsample(image, block_size=2)
    return [px / 255.0 - 0.5 for row in grid_14x14 for px in row]


def one_hot(label: int, num_classes: int = 10) -> list[float]:
    """Convert an integer label (0..9) into a 10-element one-hot vector."""
    vec = [0.0] * num_classes
    vec[label] = 1.0
    return vec


def load_dataset(
    total_samples: int = 10000,
    train_ratio: float = 0.8,
    seed: int = 42,
) -> tuple[list[tuple[list[float], list[float], int]], list[tuple[list[float], list[float], int]]]:
    """Load, preprocess, shuffle, and split MNIST samples into train and test sets."""
    _, _, _, raw_images = load_idx_images(ARCHIVE_DIR / "train-images.idx3-ubyte", limit=total_samples)
    _, raw_labels = load_idx_labels(ARCHIVE_DIR / "train-labels.idx1-ubyte", limit=total_samples)

    dataset = [
        (preprocess_image(img), one_hot(lbl), lbl)
        for img, lbl in zip(raw_images, raw_labels)
    ]

    rng = random.Random(seed)
    rng.shuffle(dataset)

    split_idx = int(len(dataset) * train_ratio)
    return dataset[:split_idx], dataset[split_idx:]
### SLOP CODE ENDS

train_data, test_data = load_dataset(total_samples=1000, train_ratio=0.8, seed=42)
two_layer_model = MLP(196, [14, 10])
for layer in two_layer_model.layers:
    for neuron in layer.neurons:
        for w in neuron.w:
            w.data = w.data / (len(neuron.w) ** 0.5) 

if __name__ == "__main__":
    sample_x, sample_y, sample_lbl = train_data[0]
    print(f"Loaded {len(train_data)} train samples and {len(test_data)} test samples.")
    print(f"Input length: {len(sample_x)}, value range: [{min(sample_x):.2f}, {max(sample_x):.2f}]")
    print(f"Sample label: {sample_lbl}, one-hot: {sample_y}")
    print(f"Model parameter count: {len(two_layer_model.parameters())}")

def loss(y_actual: list[float], y_calculated: list[float]):
    total = Value(0.0)
    for i in range(len(y_actual)):
        total+= (y_actual[i] - y_calculated[i])**2
    return total

#hyperparameters
lr = 0.05
weight_decay = 0.001


def soft_max(raw_scores: list[Value]):
    e_sum = Value(0.0)
    changed_scores = []
    for i in range(len(raw_scores)):
        changed_scores.append(raw_scores[i].exp())
        e_sum += changed_scores[i]

    for i in range(len(raw_scores)):
        changed_scores[i] = changed_scores[i] / e_sum
    return changed_scores

def cross_enthropy(y_actual : list[float], y_calculated: list[float]):
    total = Value(0.0)
    for i in range(len(y_actual)):
        total -= y_actual[i] * y_calculated[i].log()
    return total

batch_size = 4

for epoch in range(10):
    count = 0
    avg_loss = 0.0

    #trying to include batches
    rng = random.Random()
    rng.shuffle(train_data)
    batch_counter = 0
    
    params = two_layer_model.parameters()

    for image in range(len(train_data)):
        ## running the model and finding loss
        calc_ps = two_layer_model(train_data[image][0])
        activations = soft_max(calc_ps)

        this_enthropy = cross_enthropy(train_data[image][1], activations)
        avg_loss += this_enthropy.data
        this_enthropy.backward()


        guess = max(range(10), key=lambda i: activations[i].data)
        if (guess == train_data[image][2]):
            count += 1

        batch_counter += 1

        if (batch_counter == batch_size or image == len(train_data) - 1):
            for p in params:
                p.data -= lr * (p.grad/ batch_counter  + weight_decay * p.data)
            batch_counter = 0
            two_layer_model.zero_grad()

    avg_loss = avg_loss / len(train_data)
    print(f"This {epoch} epoch training cross-enthropy loss is {avg_loss}, and its number of corect guesses is {count}")
    test_count = 0
    test_loss = 0.0
    for test_image in range(len(test_data)):
        test_p = two_layer_model(test_data[test_image][0])
        test_activs = soft_max(test_p)

        one_enthropy = cross_enthropy(test_data[test_image][1], test_activs)
        test_loss += one_enthropy.data

        test_guess = max(range(10), key=lambda i: test_activs[i].data)
        if (test_guess == test_data[test_image][2]):
            test_count += 1
    test_loss = test_loss / len(test_data)
    print(f"this epoch test cross entropy loss is {test_loss}, and it made this many right answers {test_count}, {test_count/len(test_data)* 100} %")
    lr *= 0.9


