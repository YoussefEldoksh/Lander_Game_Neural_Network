import pandas as pd
from sklearn.model_selection import train_test_split

class DataProcessor:
    
    def __init__(self, filename = None):
        self.filename = filename
        self.dataframe = None
        self.minimums = []
        self.maximums = []
        
        self.input_data = []
        self.input_training_data = []
        self.input_testing_data = []
        self.input_validation_data = []
        
        self.target_data = []
        self.target_training_data = []
        self.target_testing_data = []
        self.target_validation_data = []
        
    def load_scaling(self, path="min_max.csv"):
        scaling = pd.read_csv(path, index_col=0)
        self.minimums = scaling["min"]
        self.maximums = scaling["max"]
    def load_data(self):
        data = pd.read_csv(self.filename).dropna().drop_duplicates()

        self.input_data = data[["x_position", "y_position"]]
        self.target_data = data[["y_velocity", "x_velocity"]]
        
    def process_data(self):
        
        inputs_train, input_rest, targets_train, targets_rest = train_test_split(
            self.input_data, self.target_data, test_size=0.3, random_state=42
        )
        inputs_val, inputs_test, targets_val, targets_test = train_test_split(
            input_rest, targets_rest, test_size=0.5, random_state=42
        )

        # learn min/max from the training set only and keep them for the game
        self.minimums = pd.concat([inputs_train.min(), targets_train.min()])
        self.maximums = pd.concat([inputs_train.max(), targets_train.max()])
        
        self.save_scaling()
        
        self.input_training_data = self.normalize_data(inputs_train)
        self.input_validation_data = self.normalize_data(inputs_val)
        self.input_testing_data = self.normalize_data(inputs_test)

        self.target_training_data = self.normalize_data(targets_train)
        self.target_validation_data = self.normalize_data(targets_val)
        self.target_testing_data = self.normalize_data(targets_test)
        
        
    def save_scaling(self, path="min_max.csv"):
        
        scaling = pd.DataFrame({"min": self.minimums, "max": self.maximums})
        scaling.to_csv(path, index=True)
        
    def normalize_data(self, data):
        mins = self.minimums[data.columns]
        ranges = (self.maximums[data.columns] - mins).replace(0, 1) 
        return ((data - mins) / ranges).to_numpy().tolist()
    
    def denormalize_data(self, data):
        mins = self.minimums[data.columns]
        ranges = (self.maximums[data.columns] - mins).replace(0, 1) 
        return ((data * ranges) + mins).to_numpy().tolist()

    def normalize_data_for_game(self, data):
        x_min, x_max = self.minimums["x_position"], self.maximums["x_position"]
        y_min, y_max = self.minimums["y_position"], self.maximums["y_position"]
        return [
            (data[0] - x_min) / (x_max - x_min),
            (data[1] - y_min) / (y_max - y_min),
        ]

    def denormalize_data_for_game(self, data):
        # network output order matches training targets: [y_velocity, x_velocity]
        y_min, y_max = self.minimums["y_velocity"], self.maximums["y_velocity"]
        x_min, x_max = self.minimums["x_velocity"], self.maximums["x_velocity"]
        return [
            data[0] * (y_max - y_min) + y_min,   # y velocity
            data[1] * (x_max - x_min) + x_min,   # x velocity
        ]