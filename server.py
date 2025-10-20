from typing import List, Tuple, Dict, Optional
from flwr.common import Metrics, Context, ndarrays_to_parameters, NDArrays, Scalar
from flwr.server import ServerAppComponents
from flwr.server.strategy import FedAvg
from flwr.server import ServerConfig
from net import Net, get_parameters, set_parameters, test
from utils import load_datasets2

DEVICE = "cuda" if __import__("torch").cuda.is_available() else "cpu"

def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    # Multiply accuracy of each client by number of examples used
    accuracies = [num_examples * m["accuracy"] for num_examples, m in metrics]
    examples = [num_examples for num_examples, _ in metrics]

    # Aggregate and return custom metric (weighted average)
    return {"accuracy": sum(accuracies) / sum(examples)}

def get_evaluate_fn():
    """Return an evaluation function for server-side evaluation."""
    def evaluate_fn(server_round: int, parameters: NDArrays, config: Dict[str, Scalar]):
        # Carrega o modelo global no servidor
        net = Net().to(DEVICE)
        set_parameters(net, parameters)

        # CARREGA O TESTLOADER GLOBAL (não particionado)
        # Usamos qualquer partition_id apenas para acessar a função de carregamento
        _, _, testloader_global = load_datasets2(partition_id=0)

        # Avalia no conjunto de teste global
        loss, accuracy = test(net, testloader_global)
        print(f" [Servidor] Round {server_round}: Teste Global - loss {loss:.4f}, accuracy {accuracy:.4f}")

        return loss, {"global_accuracy": accuracy}

    return evaluate_fn

def server_fn(context: Context) -> ServerAppComponents:
    """Construct components that set the ServerApp behaviour."""
    net = Net().to(DEVICE)
    params = get_parameters(net)

    # Create FedAvg strategy with CENTRALIZED evaluation
    strategy = FedAvg(
        fraction_fit=1.0,  # Sample 100% of available clients for training
        fraction_evaluate=1.0,  # Sample 100% of available clients for evaluation
        min_fit_clients=10,  # Never sample less than 10 clients for training
        min_evaluate_clients=5,  # Never sample less than 5 clients for evaluation
        min_available_clients=10,  # Wait until all 10 clients are available
        initial_parameters=ndarrays_to_parameters(params),
        evaluate_metrics_aggregation_fn=weighted_average,  # Aggregate client metrics
        # Avaliação centralizada no servidor
        evaluate_fn=get_evaluate_fn(),  # Centralized evaluation on global test set
    )

    # Configure the server for 5 rounds of training
    config = ServerConfig(num_rounds=5)

    return ServerAppComponents(strategy=strategy, config=config)