from neuron import neuron
from layer import layer
import random
import matplotlib.pyplot  as plt
from DataProcessor import DataProcessor
import csv

class network:
    def __init__(self, layers):
        self.layers = layers
        self.predictions = []
        self.errors = []
        
    def feedforward(self,targets = None, isTraining = False):
        for i in range(1,len(self.layers)):
            self.layers[i].feedforward(self.layers[i-1].outputs)
            # print(f"layer {i} values: {self.layers[i].outputs}")
        self.predictions.append(self.layers[-1].outputs)   
        if isTraining:
            self.backpropagation(targets)
    
    def backpropagation(self,targets = None):
        for i in range(len(self.layers)-1,0,-1):
            if i == len(self.layers)-1:         
                self.layers[i].backpropagation(targets, self.layers[i-1].outputs)
            else:
                self.layers[i].backpropagation(None ,self.layers[i-1].outputs, self.layers[i+1])
            
    def train_step(self, inputs, targets, isTraining = True):
        self.predictions = []
        for i in range(len(inputs)):
            self.layers[0].outputs = inputs[i]
            if isTraining:
                self.feedforward(targets[i],True)
            else:
                self.feedforward(targets[i],False)

        targets_and_predictions = list(zip(targets,self.predictions))
        for target,prediction in targets_and_predictions:
            self.errors.append(sum([(targ - pred)**2 for targ, pred in zip(target,prediction)])) 
        
        mse = sum(self.errors) * (1/(2*len(self.errors)))
        self.errors = []
        return mse
    
    def save_checkpoint(self, path="parameters_checkpoint.csv"):
        with open(path, "w", newline="" ) as csvfile:
            csv_writer = csv.writer(csvfile)
            for layer in self.layers:
                layer_i = []
                for neuron in layer.neurons:
                    layer_i.append([neuron.weights,neuron.bias])
                csv_writer.writerow(layer_i)
                
    def predict(self, inputs):
        self.predictions = []
        self.layers[0].outputs = inputs
        self.feedforward(isTraining = False)
        return [self.predictions[0][1],self.predictions[0][0]]
    
    def test_model(self):
        pass
                    

if __name__ == "__main__":
    
    #initializing training set
    dataProcessor = DataProcessor("./ce889_dataCollection.csv")
    dataProcessor.load_data()
    dataProcessor.process_data()
    
    training_set = dataProcessor.input_training_data
    training_set_targets = dataProcessor.target_training_data
    
    
    #initializing input layer
    input_layer = layer()
    
    #initializing hidden layer
    hidden_neuron_1 = neuron([random.uniform(-1,1) for _ in range(2)], 1)
    hidden_neuron_2 = neuron([random.uniform(-1,1) for _ in range(2)], 1)
    hidden_neuron_3 = neuron([random.uniform(-1,1) for _ in range(2)], 1)
    hidden_neuron_4 = neuron([random.uniform(-1,1) for _ in range(2)], 1)
    hidden_neuron_5 = neuron([random.uniform(-1,1) for _ in range(2)], 1)
    hidden_neuron_6 = neuron([random.uniform(-1,1) for _ in range(2)], 1)
    
    hidden_layer = layer([hidden_neuron_1,hidden_neuron_2,hidden_neuron_3, hidden_neuron_4, hidden_neuron_5, hidden_neuron_6])
    
    #initializing output layer
    output_neuron_1 = neuron([random.uniform(-1,1) for _ in range(6)],1)
    output_neuron_2 = neuron([random.uniform(-1,1) for _ in range(6)],1)
    
    output_layer = layer([output_neuron_1,output_neuron_2])
    
    my_network = network([input_layer,hidden_layer,output_layer])
    
    mses = []
    val_mses = []
    best_val = float("inf")
    patience = 20
    min_delta = 1e-6
    bad_epochs = 0
    max_epochs = 5000

    for epoch in range(max_epochs):
        train_mse = my_network.train_step(training_set, training_set_targets, True)
        val_mse = my_network.train_step(dataProcessor.input_validation_data,
                                        dataProcessor.target_validation_data, False)

        print(f"{epoch} mse train: {train_mse} | mse val: {val_mse}")
        mses.append(train_mse)
        val_mses.append(val_mse)

        if val_mse < best_val - min_delta:
            best_val = val_mse
            bad_epochs = 0
            my_network.save_checkpoint()
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"Early stopping at epoch {epoch}, best val mse {best_val}")
                break
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, len(mses) + 1), mses, marker="o", markersize=3)
    plt.plot(range(1, len(val_mses) + 1), val_mses, marker="x", markersize=3)
    plt.title("Training Loss per Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Mean squared error")
    plt.grid(True, alpha=0.3)
    plt.show()

    
    
    
    
    
    
    
    