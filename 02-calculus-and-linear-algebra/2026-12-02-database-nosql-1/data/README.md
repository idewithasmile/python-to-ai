# Session Data Schema — NoSQL Document Collections (MongoDB Lab)

This directory contains six self-contained JSON document collections used across the `Database - NoSQL (1)` notebooks and practice exercises. Every file mirrors standard MongoDB training schemas (`students`, `grades`, `companies`, `trips`, `inspections`, `routes`) with zero external database dependencies.

## Files

| File | Documents | Primary Concepts Demonstrated |
| :--- | :---: | :--- |
| `students.json` | 5 | Polymorphic schemas, mixed arrays, nested addresses, atomic updates (`$set`, `$unset`, `$rename`, `$inc`, `$push`) |
| `grades.json` | 5 | Arrays of embedded subdocuments (`scores`), projections, `$elemMatch` element correlation |
| `companies.json` | 14 | Numeric sorting/limiting, projections without `_id`, `$exists`, `$type` (including `null` URLs) |
| `trips.json` | 7 | Comparison/logical operators, duplicate-key pitfall, `$expr`, `$ne` vs `$not`, BSON `null` (`$type: 10`) |
| `inspections.json` | 5 | Multi-field filters and dot-notation traversal over embedded `address` subdocuments |
| `routes.json` | 5 | Intra-document field-to-field comparisons using `$expr` (`src_airport == dst_airport`) |

---

## Collection Schemas

### 1. `students.json` (5 documents)

Polymorphic student records intentionally mixing optional fields (`phone`, `address`) and heterogeneous array elements (`likes`).

| Field | BSON Type(s) | Presence | Description |
| :--- | :--- | :--- | :--- |
| `_id` | Int32 (`16`) | Required | Unique integer student identifier |
| `name` | String (`2`) | Required | Student name |
| `age` | Int32 (`16`) | Required | Student age in years |
| `mark` | Double (`1`) | Required | Grade point average |
| `likes` | Array (`4`) | Required | Interests (strings or `{ "best": ... }` subdocuments) |
| `salary` | Int32 (`16`) | Required | Monthly/annual stipend for comparison operator drills |
| `hobbies_list` | Array (`4`) | Required | Array field used to practice `$rename` and `$push` |
| `phone` | String (`2`) or Array (`4`) | Optional | Contact phone(s); demonstrates schema polymorphism |
| `address` | Object (`3`) | Optional | Embedded `{ "city": str, "postcode": str }` subdocument |

### 2. `grades.json` (5 documents)

Academic assessment records storing an array of subdocuments per student/class pair.

| Field | BSON Type(s) | Presence | Description |
| :--- | :--- | :--- | :--- |
| `_id` | String / ObjectId hex | Required | Unique document identifier |
| `student_id` | Int32 (`16`) | Required | Student identifier |
| `class_id` | Int32 (`16`) | Required | Course section identifier |
| `scores` | Array of Objects (`4`) | Required | List of `{ "type": "exam" \| "quiz" \| "homework", "score": float }` |

### 3. `companies.json` (14 documents)

Technology and enterprise company profiles with optional `ipo` and `funding_rounds` metadata.

| Field | BSON Type(s) | Presence | Description |
| :--- | :--- | :--- | :--- |
| `_id` | String (`2`) | Required | Unique company key (`c01`–`c14`) |
| `name` | String (`2`) | Required | Company display name |
| `category_code` | String (`2`) | Required | Industry sector tag |
| `number_of_employees` | Int32 (`16`) | Required | Headcount used for `sort`/`limit` and `$gt` queries |
| `founded_year` | Int32 (`16`) | Required | Founding year |
| `homepage_url` | String (`2`) or Null (`10`) | Required | Company website (`null` on one record for `$type` testing) |
| `ipo` | Object (`3`) | Optional | Present only for publicly traded firms (`valuation_amount`) |
| `funding_rounds` | Array (`4`) | Optional | Venture funding rounds (absent on one record for `$exists` testing) |

### 4. `trips.json` (7 documents)

Urban bike-share trip records modeled after NYC Citi Bike training datasets.

| Field | BSON Type(s) | Presence | Description |
| :--- | :--- | :--- | :--- |
| `_id` | String (`2`) | Required | Unique trip identifier (`t01`–`t07`) |
| `tripduration` | Int32 (`16`) | Required | Trip duration in seconds |
| `birth year` | Int32 (`16`) | Required | Rider birth year (note space in field name) |
| `usertype` | String (`2`) | Optional | `"Subscriber"` or `"Customer"` (omitted on `t06` to test `$ne`/`$not`) |
| `start station name` | String (`2`) or Null (`10`) | Required | Origin station (`null` on `t05`) |
| `end station name` | String (`2`) or Null (`10`) | Required | Destination station (`null` on `t03`) |

### 5. `inspections.json` (5 documents)

Municipal business inspection records with an embedded `address` subdocument.

| Field | BSON Type(s) | Presence | Description |
| :--- | :--- | :--- | :--- |
| `_id` | String / ObjectId hex | Required | Unique document identifier |
| `id` | String (`2`) | Required | Inspection case reference |
| `certificate_number` | Int32 (`16`) | Required | Regulatory certificate number |
| `business_name` | String (`2`) | Required | Registered business name |
| `sector` | String (`2`) | Required | Regulated industry sector |
| `result` | String (`2`) | Required | Inspection outcome (`"Violation Issued"`, `"No Violation Issued"`, `"Pass"`) |
| `address` | Object (`3`) | Required | Embedded `{ "city": str, "zip": int, "street": str }` |

### 6. `routes.json` (5 documents)

Commercial flight route segments connecting origin and destination IATA airport codes.

| Field | BSON Type(s) | Presence | Description |
| :--- | :--- | :--- | :--- |
| `_id` | String / ObjectId hex | Required | Unique route identifier |
| `src_airport` | String (`2`) | Required | Origin 3-letter IATA airport code |
| `dst_airport` | String (`2`) | Required | Destination 3-letter IATA airport code |
| `airplane` | String (`2`) | Required | Aircraft equipment code |
| `airline` | String (`2`) | Required | Operating carrier name |
