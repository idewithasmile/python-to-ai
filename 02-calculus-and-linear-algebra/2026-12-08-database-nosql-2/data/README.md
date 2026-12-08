# Session Data Schema — MongoDB Aggregation & Indexing Lab

This directory contains five compact, self-contained JSON document collections extracted as representative subsets of standard MongoDB sample datasets (`companies`, `grades`, `posts`, `trips`, `zips`) so every notebook in `Database - NoSQL (2)` runs offline with zero external database dependencies.

## Files

| File | Documents | Primary Concepts Demonstrated |
| :--- | :---: | :--- |
| `companies.json` | 25 | `$match` ranges, `$project` computed fields, `$ifNull`, `$cond`, `$group` averages, `$sortByCount`, single-field index benchmarks |
| `trips.json` | 20 | Date comparisons, arithmetic (`$divide`, `$round`), string `$concat`, `$month`, `$addFields`, `$bucket`, `$bucketAuto`, `$facet`, partial indexes |
| `zips.json` | 20 | Multi-field `$match` + `$project` (`_id: 0`), geographic coordinates (`loc.x`, `loc.y`), population filtering and state-level aggregation |
| `grades.json` | 19 | Array expressions (`$isArray`, `$first`, `$size`), `$unwind` / score analytics, compound index prefix rule (`student_id`, `class_id`) |
| `posts.json` | 10 | Nested comment arrays, tag frequencies (`$sortByCount`), conditional expressions, and document-level text metadata |

---

## Collection Schemas

### 1. `companies.json` (25 documents)

Technology and enterprise company profiles covering founding years across 2005–2010 and earlier/later cohorts, including both populated and `null` headcounts.

| Field | BSON Type(s) | Presence | Description |
| :--- | :--- | :--- | :--- |
| `_id` | String (`2`) | Required | 24-character hex identifier |
| `name` | String (`2`) | Required | Company display name |
| `category_code` | String (`2`) | Required | Industry category tag (`web`, `software`, `games_video`, `mobile`, `advertising`, etc.) |
| `number_of_employees` | Int32 (`16`) or Null (`10`) | Required | Employee count (`null` on select records to exercise `$ifNull`) |
| `founded_year` | Int32 (`16`) or Null (`10`) | Required | Founding year |
| `founded_month` | Int32 (`16`) or Null (`10`) | Required | Founding month (1–12 or `null`) |
| `homepage_url` | String (`2`) or Null (`10`) | Required | Company website URL |
| `total_money_raised` | String (`2`) | Required | Formatted funding total string (for example, `"$39.8M"`) |
| `offices` | Array of Objects (`4`) | Required | Up to one office subdocument (`description`, `address1`, `city`, `state_code`, `country_code`, `latitude`, `longitude`) |

### 2. `trips.json` (20 documents)

Bike-share trip records spanning durations under 100 s, 100–999 s, 1,000–9,999 s, and 10,000+ s, as well as timestamps after `2016-01-05`.

| Field | BSON Type(s) | Presence | Description |
| :--- | :--- | :--- | :--- |
| `_id` | String (`2`) | Required | 24-character hex identifier |
| `tripduration` | Int32 (`16`) | Required | Trip duration in seconds |
| `start station id` | Int32 (`16`) | Required | Numeric origin station ID |
| `start station name` | String (`2`) | Required | Origin station name |
| `end station id` | Int32 (`16`) | Required | Numeric destination station ID |
| `end station name` | String (`2`) | Required | Destination station name |
| `bikeid` | Int32 (`16`) | Required | Bicycle asset identifier |
| `usertype` | String (`2`) | Required | `"Subscriber"` or `"Customer"` |
| `birth year` | Int32 (`16`) or String (`2`) | Required | Rider birth year (empty string on select `Customer` records) |
| `start station location` | Object (`3`) | Required | GeoJSON Point `{ "type": "Point", "coordinates": [lon, lat] }` |
| `end station location` | Object (`3`) | Required | GeoJSON Point `{ "type": "Point", "coordinates": [lon, lat] }` |
| `start time` | ISO-8601 String (`2`) | Required | Trip start timestamp in UTC |
| `stop time` | ISO-8601 String (`2`) | Required | Trip stop timestamp in UTC |

### 3. `zips.json` (20 documents)

US postal zip code records including `HOUSTON` entries both above and below `pop: 40000`, plus additional cities across multiple states.

| Field | BSON Type(s) | Presence | Description |
| :--- | :--- | :--- | :--- |
| `_id` | String (`2`) | Required | 24-character hex identifier |
| `city` | String (`2`) | Required | Uppercase municipality name |
| `zip` | String (`2`) | Required | 5-digit postal ZIP code |
| `loc` | Object (`3`) | Required | Geographic coordinate pair `{ "y": lat, "x": lon }` |
| `pop` | Int32 (`16`) | Required | Estimated population |
| `state` | String (`2`) | Required | 2-letter US state abbreviation |

### 4. `grades.json` (19 documents)

Student assessment documents including `(student_id: 1, class_id: 329)` alongside single-field matches for compound-index prefix drills.

| Field | BSON Type(s) | Presence | Description |
| :--- | :--- | :--- | :--- |
| `_id` | String (`2`) | Required | 24-character hex identifier |
| `student_id` | Int32 (`16`) | Required | Student identifier |
| `class_id` | Int32 (`16`) | Required | Course section identifier |
| `scores` | Array of Objects (`4`) | Required | List of `{ "type": "exam" \| "quiz" \| "homework", "score": float }` |

### 5. `posts.json` (10 documents)

Blog post documents with embedded comment subdocuments and tag arrays for array-expression and `$sortByCount` exercises.

| Field | BSON Type(s) | Presence | Description |
| :--- | :--- | :--- | :--- |
| `_id` | String (`2`) | Required | 24-character hex identifier |
| `title` | String (`2`) | Required | Post headline |
| `author` | String (`2`) | Required | Post author handle |
| `permalink` | String (`2`) | Required | URL slug identifier |
| `body` | String (`2`) | Required | Post excerpt text |
| `tags` | Array of Strings (`4`) | Required | Topic keywords |
| `comments` | Array of Objects (`4`) | Required | Up to two `{ "body": str, "email": str, "author": str }` subdocuments |
| `date` | ISO-8601 String (`2`) | Required | Publication timestamp |
