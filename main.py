import flwr
from flwr.client import ClientApp
from flwr.server import ServerApp
from flwr.simulation import run_simulation
from client import client_fn
from server import server_fn
from utils import NUM_PARTITIONS

# Define the device for computation
DEVICE = "cuda" if __import__("torch").cuda.is_available() else "cpu"
print(f"Training on {DEVICE}")
print(f"Flower {flwr.__version__} / PyTorch {__import__('torch').__version__}")

# Create the ClientApp
client = ClientApp(client_fn=client_fn)

# Create the ServerApp
server = ServerApp(server_fn=server_fn)

# Specify the resources each of your clients need
backend_config = {"client_resources": {"num_cpus": 1, "num_gpus": 0.0}}

# When running on GPU, assign an entire GPU for each client
if DEVICE == "cuda":
    backend_config = {"client_resources": {"num_cpus": 1, "num_gpus": 1.0}}

# Run the simulation
if __name__ == "__main__":
    run_simulation(
        server_app=server,
        client_app=client,
        num_supernodes=NUM_PARTITIONS,
        backend_config=backend_config,
    )