import socket
from utils.shared import get_cpu_avai_freq, get_gpu_avai_freq
import random
import time
# from utils.Manager import IP_ADDR, SERVER_PORT

class Connector_client:
    def __init__(self, ip, port):
        self.ip = ip
        self.port = port
        self.client_socket = None

    def connect(self):
        self.client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        print(f"Connecting to {self.ip}:{self.port}")
        self.client_socket.connect((self.ip, self.port))

    def send(self, message):
        self.client_socket.sendall(message.encode())

    def wait_for_actions(self):
        return self.client_socket.recv(512).decode()

    def close(self):
        if self.client_socket:
            self.client_socket.close()

class Connector_server:
    def __init__(self, port):
        self.port = port
        self.server_socket = None
        self.client_socket = None

    def start(self):
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.bind(("", self.port))
        self.server_socket.listen(1)
        print(f"Server listening on:{self.port}")
        self.client_socket, addr = self.server_socket.accept()
        print(f"Connection from {addr}")
        if self.client_socket:
            self.receive()
        
        

    def send(self, message):
        if self.client_socket:
            self.client_socket.sendall(message.encode())

    def receive(self):
        if self.client_socket:
            return self.client_socket.recv(8702).decode()
        else:
            print("No client connected.")
            return None

    def close(self):
        if self.client_socket:
            self.client_socket.close()
        if self.server_socket:
            self.server_socket.close()

if __name__ == "__main__":
    IP_ADDR = "192.168.1.13"
    SERVER_PORT = 44556
    client = Connector_client(IP_ADDR, SERVER_PORT)
    client.connect()

    cpu_freq_list = get_cpu_avai_freq()
    gpu_freq_list = get_gpu_avai_freq()

    from utils.Manager import manager
    m = manager()

    while True:
        cpu_cur_freq = m.get_cpu_cur_freq()[0]
        gpu_cur_freq = m.get_gpu_cur_freq()
        cpu_power, gpu_power, _ = m.read_power()
        cpu_temp, gpu_temp, tboard_temp, _ = m.read_temp()
        speed = random.randint(1, 20)
        state = (round(cpu_cur_freq), round(gpu_cur_freq), round(cpu_power), round(gpu_power), round(cpu_temp), round(gpu_temp), round(speed))

        client.send(str(state))
        actions = client.wait_for_actions()
        print(f"Received: {actions}")
        time.sleep(1)
