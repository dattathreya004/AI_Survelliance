
from getpass import getpass
from database import init_db, create_user

init_db()

username = input("Enter new username: ")
password = getpass("Enter password: ")

success, message = create_user(username, password, "User")

print(message)
