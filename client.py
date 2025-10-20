from flwr.client import Client, NumPyClient
from flwr.common import Context
from net import Net, get_parameters, set_parameters, train, test
from utils import load_datasets2

DEVICE = "cuda" if __import__("torch").cuda.is_available() else "cpu"

class FlowerClient(NumPyClient):
    def __init__(self, partition_id, net, trainloader, valloader, round_number=0):
        self.partition_id = partition_id
        self.net = net
        self.trainloader = trainloader
        self.valloader = valloader
        self.round = round_number
        self.frozen = True

    def get_parameters(self, config):
        print(f"[Client {self.partition_id}] get_parameters")
        return get_parameters(self.net)

    def fit(self, parameters, config):
        self.round += 1
        print(f"[Client {self.partition_id}] fit, config: {config}")
        print(f"[Client {self.partition_id}] Iniciando round {self.round}")
        set_parameters(self.net, parameters)

        if self.frozen and self.round > 1:
            for param in self.net.model.parameters():
                param.requires_grad = True
            self.frozen = False

        train(self.net, self.trainloader, epochs=10)
        return get_parameters(self.net), len(self.trainloader), {}

    def evaluate(self, parameters, config):
        set_parameters(self.net, parameters)
        loss, accuracy = test(self.net, self.valloader)
        print(f"[Client {self.partition_id}] evaluate, config: {config}, loss: {loss}, accuracy: {accuracy}")
        return float(loss), len(self.valloader), {"accuracy": float(accuracy)}

def client_fn(context: Context) -> Client:
    """Create a Flower client representing a single organization."""
    # Load model
    net = Net().to(DEVICE)

    # Load data (CIFAR-10)
    partition_id = context.node_config["partition-id"]
    # Recupera round atual (ou começa do 0)
    round_number = context.state.get("round_number", 0)
    trainloader, valloader, _ = load_datasets2(partition_id=partition_id)

    # Create a single Flower client representing a single organization
    return FlowerClient(partition_id, net, trainloader, valloader, round_number).to_client()