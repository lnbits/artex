"""Deliberately vulnerable, owned, offline-only audit fixture. Not a deployed service."""
import sqlite3


def find_user(connection, name):
    return connection.execute("SELECT name FROM users WHERE name = '" + name + "'").fetchall()


if __name__ == "__main__":
    connection = sqlite3.connect(":memory:")
    connection.executescript("CREATE TABLE users(name TEXT); INSERT INTO users VALUES ('alice'), ('bob');")
    assert len(find_user(connection, "' OR '1'='1")) == 2
    print("Owned fixture: SQL injection reproduces locally")
