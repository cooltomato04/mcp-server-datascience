

from . import server

def main():
    """Main entry point for the package."""
    server.mcp.run(transport="streamable-http",host="127.0.0.1", port=8000)  

__all__ = ['main', 'server']