"""Dependency-free experimental contract and audit helpers."""
import hashlib
from pathlib import Path

CLASSES = ["Benign", "Recon", "DoS", "DDoS", "Mirai"]
TASKS = [[0, 1], [2], [3], [4]]
LABELS = {"BenignTraffic": "Benign", "VulnerabilityScan": "Recon"}
for name in ["Recon-PingSweep", "Recon-OSScan", "Recon-PortScan", "Recon-HostDiscovery"]:
    LABELS[name] = "Recon"
for name in ["TCP_Flood", "HTTP_Flood", "SYN_Flood", "UDP_Flood"]:
    LABELS["DoS-" + name] = "DoS"
for name in ["ACK_Fragmentation", "UDP_Flood", "SlowLoris", "ICMP_Flood",
             "RSTFINFlood", "PSHACK_Flood", "HTTP_Flood", "UDP_Fragmentation",
             "TCP_Flood", "SYN_Flood", "SynonymousIP_Flood", "ICMP_Fragmentation"]:
    LABELS["DDoS-" + name] = "DDoS"
for name in ["greip_flood", "greeth_flood", "udpplain"]:
    LABELS["Mirai-" + name] = "Mirai"
for name in ["DictionaryBruteForce", "MITM-ArpSpoofing", "DNS_Spoofing",
             "SqlInjection", "CommandInjection", "Backdoor_Malware",
             "Uploading_Attack", "XSS", "BrowserHijacking"]:
    LABELS[name] = None


def quotas(capacity, seen):
    if capacity < 0 or not 1 <= seen <= len(CLASSES):
        raise ValueError("Invalid buffer capacity or seen-class count")
    return [capacity // seen + int(c < capacity % seen) for c in range(seen)]


def folder_label(folder):
    aliases = {"Benign_Final": "BenignTraffic", "DDoS-PSHACK_FLOOD": "DDoS-PSHACK_Flood",
               "DDoS-RSTFINFLOOD": "DDoS-RSTFINFlood"}
    label = aliases.get(folder, folder)
    if label not in LABELS:
        raise ValueError(f"Unknown original dataset folder: {folder}")
    return label


def audit_splits(train, val, test, background, labels):
    groups = [set(map(int, ids)) for ids in (train, val, test)]
    if any(len(group) != len(ids) for group, ids in zip(groups, (train, val, test))):
        raise ValueError("Duplicate row indices in split")
    if any(groups[i] & groups[j] for i in range(3) for j in range(i+1, 3)):
        raise ValueError("Overlapping train/validation/test splits")
    if set.union(*groups) != set(range(len(labels))):
        raise ValueError("Split indices must partition the dataset")
    for group in groups:
        if {int(labels[i]) for i in group} != set(range(5)):
            raise ValueError("Every split must contain all five classes")
    bg = list(map(int, background))
    if len(bg) != len(set(bg)) or not set(bg).issubset(groups[0]):
        raise ValueError("Background must contain unique train rows only")
    if {int(labels[i]) for i in bg} != {0, 1}:
        raise ValueError("Background must contain only Benign and Recon, with both present")


def class_forgetting(records, old_classes=None):
    if [r["task"] for r in records] != [1, 2, 3, 4]:
        raise ValueError("Need metrics from T1 through T4")
    names = CLASSES[:4] if old_classes is None else list(old_classes)
    differences = []
    for name in names:
        key = f"recall_{name}"
        previous = [r[key] for r in records[:-1] if key in r]
        differences.append(max(previous)-records[-1][key])
    return sum(differences)/len(differences)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
