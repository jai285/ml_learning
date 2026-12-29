
from engine import Value
import random

class Module:
    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0.0

    def parameters(self):
        return []

class Neuron(Module):
    def __init__(self,n_in,nonlin=True):
        self.w=[Value(random.uniform(-1,1)) for _ in range(n_in)]
        self.b=Value(0)
        self.nonlin=nonlin

    def __call__(self,x):
        result=sum((wi*xi for wi,xi in zip(self.w,x)),self.b)
        return result.relu() if self.nonlin else result

    def parameters(self):
        return self.w + [self.b]


class Layer(Module):
    def __init__(self,n_in,n_out,**kwargs):
        self.neurons=[Neuron(n_in,**kwargs) for _ in range(n_out)]
    def __call__(self,x):
        out=[n(x) for n in self.neurons]
        return out[0] if len(out)==1 else out
    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]

class MLP(Module):
    def __init__(self,n_in,n_out):
        size=[n_in] + n_out
        self.layers=[Layer(size[i],size[i+1],nonlin=i!=len(n_out)-1) for i in range(len(n_out)) ]

    def __call__(self,x):
        for layer in self.layers:
            x=layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

if __name__ == "__main__":
    model = MLP(3, [4, 4, 1])
    print("Total parameters:", len(model.parameters()))  # 41
    print("Sample output:", model([2.0, 3.0, -1.0]))
