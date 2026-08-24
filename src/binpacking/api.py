"""MySQL-backed public Bin Packing environment API."""

from src.mcio_runtime.mysql_api import create_mysql_domain_app


app = create_mysql_domain_app("binpacking")
