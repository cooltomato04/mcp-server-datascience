import requests
import json

response = requests.post(
    "http://127.0.0.1:8000/mcp",
    json={
        "jsonrpc": "2.0",
        "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {
                "name": "test-client",
                "version": "1.0.0"
            }
        },
        "id": 1
    },
    headers={
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream"
    },
    timeout=5
)

print(f"Status: {response.status_code}")
print(f"Response: {response.text}")