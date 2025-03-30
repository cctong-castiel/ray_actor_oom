import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import ray
from ray import tune
from ray.air import session
from ray.air.checkpoint import Checkpoint
from ray.tune.schedulers import ASHAScheduler

EPOCHS = 1

os.environ['TUNE_DISABLE_STRICT_METRIC_CHECKING'] = '1'

# Dataset object
class Dataset(torch.utils.data.Dataset):

    def __init__(self, df):
        self.labels = [0 if label == 0 else 1 for label in df['target']]
        self.features = df.drop(columns=['target'], axis=1).values.tolist()

    def classes(self):
        return self.labels

    def __len__(self):
        return len(self.labels)

    def get_batch_labels(self, idx):
        return np.array(self.labels[idx])

    def get_batch_features(self, idx):
        return np.array(self.features[idx])

    def __getitem__(self, idx):
        batch_features = self.get_batch_features(idx)
        batch_y = self.get_batch_labels(idx)

        return batch_features, batch_y


# Build neural network model
def build_model(config):
    
    in_features = 13

    print(f"n_unit now: {config['n_unit']}")
    
    return nn.Sequential(
    

        nn.Linear(in_features, config['n_unit']),
        nn.LeakyReLU(),
        nn.Linear(config['n_unit'], 2),
        nn.LeakyReLU()
        
    )

class Net(nn.Module):
    in_features = 13
    def __init__(self, n_unit):
        super(Net, self).__init__()
        self.n_unit = n_unit
        self.layer1 = nn.Linear(self.in_features, self.n_unit)
        self.layer2 = nn.Linear(self.n_unit, 2)

    def forward(self, x):
        x = F.leaky_relu(self.layer1(x))
        x = F.leaky_relu(self.layer2(x))
        return x


def build_model_custom(trial):
    
    # Suggest the number of layers of neural network model
    n_layers = trial.suggest_int("n_layers", 1, 3)
    layers = []

    in_features = 13
    
    for i in range(n_layers):
        
        # Suggest the number of units in each layer
        out_features = trial.suggest_int("n_units_l{}".format(i), 4, 18)
        
        layers.append(nn.Linear(in_features, out_features))
        layers.append(nn.LeakyReLU())

        in_features = out_features
        
    layers.append(nn.Linear(in_features, 2))
    layers.append(nn.LeakyReLU())

    return nn.Sequential(*layers)

 
# Train and evaluate the accuarcy of neural network model
def train_and_evaluate(config):

    # prepare model
    model = Net(config['n_unit'])

    # df = io.load('heart_label')
    df = pd.read_csv('/wdd0/castiel_workspace/mlops-hyperparamtuning-examples/mlops-hyperparamtuning-examples/data/01_raw/heart.csv')
    df = pd.get_dummies(df)
    print(f"df2: {df.head()}")
    
    train_data, val_data = train_test_split(df, test_size = 0.2, random_state = 42)
    train, val = Dataset(train_data), Dataset(val_data)

    train_dataloader = torch.utils.data.DataLoader(train, batch_size=2, shuffle=True)
    val_dataloader = torch.utils.data.DataLoader(val, batch_size=2)

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = getattr(optim, config['optimizer'])(model.parameters(), lr= config['lr'])

    loaded_checkpoint = session.get_checkpoint()
    if loaded_checkpoint:
        with loaded_checkpoint.as_directory() as loaded_checkpoint_dir:
           model_state, optimizer_state = torch.load(os.path.join(loaded_checkpoint_dir, "checkpoint.pt"))
        model.load_state_dict(model_state)
        optimizer.load_state_dict(optimizer_state)

    if use_cuda:

        model = model.cuda()
        criterion = criterion.cuda()

    for epoch_num in range(EPOCHS):

        total_acc_train = 0
        total_loss_train = 0

        for train_input, train_label in train_dataloader:

            train_label = train_label.to(device)
            train_input = train_input.to(device)

            output = model(train_input.float())
            
            batch_loss = criterion(output, train_label.long())
            total_loss_train += batch_loss.item()
            
            acc = (output.argmax(dim=1) == train_label).sum().item()
            total_acc_train += acc

            model.zero_grad()
            batch_loss.backward()
            optimizer.step()
        
        total_acc_val = 0
        total_loss_val = 0
        val_steps = 0
        val_loss = 0.0

        with torch.no_grad():

            for val_input, val_label in val_dataloader:

                val_label = val_label.to(device)
                val_input = val_input.to(device)

                output = model(val_input.float())

                batch_loss = criterion(output, val_label.long())
                total_loss_val += batch_loss.item()

                val_loss += batch_loss.cpu().numpy()
                val_steps += 1
                
                acc = (output.argmax(dim=1) == val_label).sum().item()
                total_acc_val += acc
        
        accuracy = total_acc_val/len(val_data)
        loss = total_loss_val/len(val_data)

        os.makedirs("ray_kedro_model", exist_ok=True)
        torch.save(
            (model.state_dict(), optimizer.state_dict()), "ray_kedro_model/checkpoint.pt")
        checkpoint = Checkpoint.from_directory("ray_kedro_model")
        session.report({"loss": val_loss/val_steps}, checkpoint=checkpoint)

        for parameter in model.parameters():
            print(f"parameter {parameter}: {parameter.data}\n")

    return accuracy
  
 # Define a set of hyperparameter values, build the model, train the model, and evaluate the accuracy 
def objective(param):

    # model = build_model(config)
    
    accuracy = train_and_evaluate(param)

    return accuracy

ray.init(ignore_reinit_error=True)

config = {
    'max_num_epochs': 2,
    'metric': 'loss',
    'mode': 'min',
    'num_samples': 2
}

# define a search space
search_space = {
        'lr': tune.loguniform(1e-5, 1e-1),
        'optimizer': tune.choice(["Adam", "RMSprop", "SGD"]),
        'n_unit': tune.choice([12, 13])
    }

# scheduler
scheduler = ASHAScheduler(
    max_t=config['max_num_epochs'],
    grace_period=1,
    reduction_factor=2
)

gpus_per_trial = 2

tuner = tune.Tuner(
    tune.with_resources(
        tune.with_parameters(train_and_evaluate),
        resources={'cpu': 2, "gpu": gpus_per_trial}
    ), 
    param_space=search_space,
    tune_config=tune.TuneConfig(
        metric='loss',
        mode='min',
        scheduler=scheduler,
        num_samples=config['num_samples']
    )
)
results = tuner.fit()
print(results.get_best_result('loss', 'min').config)

ray.shutdown()