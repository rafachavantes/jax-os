CREATE UNIQUE INDEX mutations_provider_credential_operation ON mutations (json_extract(payload, '$.operation_id'))
    WHERE kind = 'provider-credential' AND json_valid(payload) AND json_extract(payload, '$.operation_id') IS NOT NULL;
  CREATE UNIQUE INDEX mutations_provider_credential_active ON mutations (json_extract(payload, '$.provider_id'))
    WHERE kind = 'provider-credential' AND json_valid(payload)
      AND json_extract(payload, '$.provider_id') IS NOT NULL
      AND json_extract(payload, '$.stage') NOT IN ('done', 'not-applied');