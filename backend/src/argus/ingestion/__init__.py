"""Document ingestion: parse, chunk, embed, index.

Runs in the arq worker, never in the request path. Parsing a 40-page PDF and
embedding its chunks on CPU takes tens of seconds; doing that inside an HTTP
request holds a connection open and -- because every step of it is synchronous --
blocks the event loop for every other request in the process.
"""
