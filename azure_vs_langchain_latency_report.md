# Azure OpenAI vs LangChain Latency Benchmark (Structured Outputs)

## Configuration
- Runs per client: `5`
- Output mode: **Structured JSON validated via Pydantic**

### Prompt
```text

        List all the films where Leonardo DiCaprio makes an appearance.
        Return ONLY valid JSON following this schema:
        
        ```json
        {
          "items": [
            {
              "movie": "Movie title",
              "characterType": "protagonist" | "secondary"
            }
          ]
        }
        ```
        
        Do not include explanations.
        
```

## Results

| Client | Mean (ms) | Std (ms) | Min (ms) | Max (ms) |
|--------|----------:|---------:|---------:|---------:|
| Azure SDK Direct | 2407.7 | 377.4 | 2172.7 | 3157.5 |
| LangChain | 3984.7 | 441.8 | 3619.3 | 4644.1 |

➡️ **LangChain is 1577.0 ms slower on average.**

## Schema Used

```json
{
  "$defs": {
    "MovieAppearance": {
      "additionalProperties": false,
      "description": "Model representing a single movie appearance by Leonardo DiCaprio.",
      "properties": {
        "characterType": {
          "description": "protagonist or secondary",
          "title": "Charactertype",
          "type": "string"
        },
        "movie": {
          "description": "Movie title",
          "title": "Movie",
          "type": "string"
        }
      },
      "required": [
        "movie",
        "characterType"
      ],
      "title": "MovieAppearance",
      "type": "object"
    }
  },
  "additionalProperties": false,
  "description": "Wrapper model representing a list of appearances.",
  "properties": {
    "items": {
      "items": {
        "$ref": "#/$defs/MovieAppearance"
      },
      "title": "Items",
      "type": "array"
    }
  },
  "required": [
    "items"
  ],
  "title": "MovieAppearanceList",
  "type": "object"
}
```