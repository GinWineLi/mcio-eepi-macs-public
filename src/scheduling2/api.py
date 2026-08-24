"""MySQL-backed public Job-Shop environment API."""

from src.mcio_runtime.mysql_api import create_mysql_domain_app


app = create_mysql_domain_app("jobshop")
