import os
import gzip
import dpkt
from pathlib import Path

class PCAPReader:
    """
    Efficiently streams packets from all .pcap and .pcap.gz files in a directory.
    - Handles multiple files sequentially.
    - Uses gzip.open for compressed files.
    - Streaming approach avoids memory issues with large datasets.
    """
    def __init__(self, directory_path):
        self.directory_path = Path(directory_path)
        self.files = self._get_pcap_files()
        
    def _get_pcap_files(self):
        extensions = ['*.pcap', '*.pcap.gz']
        pcap_files = []
        if self.directory_path.exists() and self.directory_path.is_dir():
            for ext in extensions:
                pcap_files.extend(list(self.directory_path.glob(ext)))
        return sorted(pcap_files)

    def stream_packets(self):
        """
        Yields (timestamp, raw_packet) for every packet in the directory.
        """
        for file_path in self.files:
            print(f"[INFO] Streaming packets from: {file_path.name}")
            
            # Handle compressed vs. regular files
            opener = gzip.open if file_path.suffix == '.gz' else open
            mode = 'rb'
            
            try:
                with opener(str(file_path), mode) as f:
                    pcap = dpkt.pcap.Reader(f)
                    for ts, pkt in pcap:
                        yield ts, pkt
            except Exception as e:
                print(f"[ERROR] Failed to read {file_path.name}: {e}")

class MockPCAPReader:
    """
    Generates synthetic packets for pipeline testing when PCAPs are unavailable.
    """
    def __init__(self, num_packets=10000):
        self.num_packets = num_packets

    def stream_packets(self):
        import time
        import random
        start_ts = time.time()
        
        for i in range(self.num_packets):
            ts = start_ts + i * 0.001 # 1ms gap
            # Fake raw packet (not used for features in this stage, just for pipeline)
            # Actually, feature extractor will need layer 3/4 info.
            # I'll provide fake IP/TCP/UDP headers.
            # 14 (Ethernet) + 20 (IP) + 20 (TCP) = 54 bytes
            pkt = b'\x00'*54 
            yield ts, pkt
