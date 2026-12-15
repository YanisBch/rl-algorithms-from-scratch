from collections import deque
from random import sample

class ReplayBuffer:
    
    def __init__(self, size):
        self.deque = deque(maxlen=size)
        
    def add(self, element):
        self.deque.append(element)
    
    def sample(self, batch_size):
        return sample(self.deque, batch_size)
        
    def __len__(self):
        return len(self.deque)