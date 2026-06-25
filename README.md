# Case Study 17: Water Quality Classification

**Developer:** Mwizerwa Aime Rachel  
**Objective:** High-fidelity platform deploying machine learning models via a lightweight, reactive Flask dashboard application designed to analyze and evaluate potable vs non-potable water conditions.

## Data Dictionary
| Attribute | Type | Description |
| :--- | :--- | :--- |
| `pH` | Float | Power of Hydrogen scale tracking baseline acidity/alkalinity values (0-14). |
| `turbidity` | Float | Clarity quantification using NTU metric. |
| `dissolved_oxygen` | Float | Dissolved active oxygen levels metric quantified in mg/L units. |
| `conductivity` | Float | Electrical conductance metrics mapped as µS/cm. |
| `nitrates` | Float | Nitrogen compound concentration scales (mg/L). |
| `water_quality` | Integer | **Target Vector Label** [0: Unsafe / Non-Potable, 1: Safe / Potable] |

## How to Spin Up the Platform Locally
1. Install system requirements:
   ```bash
   pip install -r requirements.txt