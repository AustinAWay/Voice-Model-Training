from http.client import HTTPConnection
import socket
from threading import Thread
import unittest

from voice_tester import create_server


class BrowserConnections(unittest.TestCase):
    def test_idle_connection_does_not_block_another_tab(self):
        with create_server(None, 0, styles_list=['neutral'], choices=[('gated','Original')], title='Vowels') as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with socket.create_connection(server.server_address) as idle:
                    idle.sendall(b'GET / HTTP/1.1\r\n')
                    tab = HTTPConnection(*server.server_address, timeout=2)
                    try:
                        tab.request('GET', '/?direct=1')
                        response = tab.getresponse()
                        self.assertEqual(response.status, 200)
                        self.assertIn(b'Vowels', response.read())
                    finally:
                        tab.close()
                    idle.sendall(b'Host: localhost\r\n\r\n')
                    with idle.makefile('rb') as completed:
                        self.assertIn(b'200 OK', completed.read())
            finally:
                server.shutdown()
                thread.join()
