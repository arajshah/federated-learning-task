"""Server-side code for local federated learning experiments.

Runs the Flower FedAvg server: starts rounds, collects client updates,
and averages them into the shared model.
The local simulation uses this package to coordinate multiple clients.
"""
