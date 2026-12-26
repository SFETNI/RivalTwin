# Warwick data guide

The research screens read a public battery dataset. It is not included here.

- Begum Gulsoy, Timothy Vincent, Quang Ngo, Mona Faraji Niri and James Marco. *Dataset of internal temperature during lithium-ion battery ageing*. Mendeley Data, version 2, 3 June 2026. [DOI 10.17632/bf6fksxpp2.2](https://doi.org/10.17632/bf6fksxpp2.2). Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), separate from the licence of this software.
- Gulsoy et al. *Data in Brief* 69 (2026), 113403. [DOI 10.1016/j.dib.2026.113403](https://doi.org/10.1016/j.dib.2026.113403). This article describes the experiment.

The dataset covers six LG Chem INR21700 M50 cells. Three of them have a sensor in the core.

| Folder in the dataset | Contents |
|---|---|
| `ShortTermAgeing_100cycles` | Ageing, with a reference test every 20 cycles |
| `LongTermAgeing_450cycles` | Further ageing, with a reference test every 50 cycles |
| `LoadProfileTesting` | Vehicle load profile and the cells' response |

## How RivalTwin reads it

- The reader takes only the columns it needs: time, current, surface temperature and, on request, voltage. It recognises the core column by its label and never decodes its values. A core measurement can therefore still serve as a blind test.
- The original files are never changed.
- Clocks need care. Step time, programme time and the temperature logger can have different starting points, and some records continue in a second file.
- The chamber was set to 25 °C. The [method](method.md#uncertain-reference-temperature) treats this level as uncertain.
- Three cells with a core sensor are few. Any test on them would be modest evidence.
