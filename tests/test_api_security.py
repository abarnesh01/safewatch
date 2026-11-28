import asyncio
import json
import os
import unittest
from unittest.mock import patch

from fastapi import HTTPException

from api.security import (
    authenticate_token,
    authenticate_websocket_token,
    require_role,
    websocket_auth_allowed,
)


class ApiSecurityTests(unittest.TestCase):
    def setUp(self):
        self.token = "t" * 40
        self.env = patch.dict(os.environ, {
            "SAFEWATCH_API_TOKENS": json.dumps([{
                "token": self.token, "subject": "tester", "role": "operator"
            }])
        })
        self.env.start()

    def tearDown(self):
        self.env.stop()

    def test_valid_token_and_websocket_token(self):
        self.assertEqual(authenticate_token(self.token, "test-ip"), {
            "subject": "tester", "role": "operator"
        })
        self.assertEqual(authenticate_websocket_token(self.token, "test-ws" )["role"], "operator")

    def test_invalid_or_missing_configuration_fails_closed(self):
        self.assertIsNone(authenticate_token("wrong"))
        with patch.dict(os.environ, {"SAFEWATCH_API_TOKENS": "not-json"}):
            self.assertIsNone(authenticate_token(self.token))
        with patch.dict(os.environ, {"SAFEWATCH_API_TOKENS": "[]"}):
            self.assertIsNone(authenticate_websocket_token(self.token))

    def test_role_denial(self):
        dependency = require_role("admin")
        with self.assertRaises(HTTPException) as raised:
            asyncio.run(dependency({"subject": "tester", "role": "operator"}))
        self.assertEqual(raised.exception.status_code, 403)
        self.assertEqual(asyncio.run(require_role("viewer")({"role": "operator"}))["role"], "operator")

    def test_websocket_auth_throttle(self):
        outcomes = [websocket_auth_allowed("unit-test-throttle-ip") for _ in range(125)]
        self.assertEqual(sum(outcomes), 120)
        self.assertFalse(outcomes[-1])


if __name__ == "__main__":
    unittest.main()
