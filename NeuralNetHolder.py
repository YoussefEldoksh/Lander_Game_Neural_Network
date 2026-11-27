from network import network
import csv
from layer import layer
from neuron import neuron
from DataProcessor import DataProcessor
import pandas as pd
class NeuralNetHolder:

    def __init__(self):
        super().__init__()
        self.data_processor = DataProcessor()
        self.data_processor.load_scaling()
        
        
    def load_network(self, path="parameters_checkpoint.csv"):
        input_layer = layer()
        layers = [input_layer]
        my_network = None
       
        
        with open(path, encoding="utf-8") as csv_file:
            reader = csv.reader(csv_file)
            for row in reader:
                if not row:
                    continue
                layers.append(self.create_layer(len(row),row))
        my_network = network(layers)
        return my_network
    
    def process_input(self, input_row):
        # print(f"input row before normalization: {input_row}")
        input_row = [float(v) for v in input_row.split(",")]
        input_row = self.data_processor.normalize_data_for_game(input_row)
        return input_row

    def predict(self, input_row):
        # WRITE CODE TO PROCESS INPUT ROW AND PREDICT X_Velocity and Y_Velocity
        
        input_row = self.process_input(input_row)
        my_network = self.load_network()
        predictions = my_network.predict(input_row)
        predictions = self.data_processor.denormalize_data_for_game(predictions)
        return predictions

    def create_layer(self, num_neurons, params):
        neurons = []
        for i in range(num_neurons):       
            params[i] = eval(params[i])
            my_neuron = neuron(params[i][0], params[i][1])
            neurons.append(my_neuron)
        return layer(neurons)

