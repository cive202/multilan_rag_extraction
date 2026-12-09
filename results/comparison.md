# Baseline vs new engine

Same harness, same model (baseline: openai/gpt-oss-120b, new: openai/gpt-oss-120b), baseline: n=60, new: n=60. Corrected labels unless stated; see labels/corrections.json.

| metric | baseline | new |
|---|---|---|
| provider calls / message | 4.58 | 0.93 |
| tokens / message | 4,344 | 1,459 |
| cost / message (USD) | $0.001696 | $0.000248 |
| cost total, 60 msgs (USD) | $0.1018 | $0.0149 |
| latency mean (s) | 9.24 | 1.34 |
| latency p95 (s) | 17.87 | 3.29 |
| answerable: answered AND grounded | 0.500 | 0.975 |
| groundedness of answers given (judge) | 0.558 | 0.975 |
| figure check pass (code) | 0.814 | 1.000 |
| correct refusals (KB can't answer) | 0.571 | 0.929 |
| false refusals (KB can answer) | 0.025 | 0.025 |
| empty replies | 3 | 0 |
| script match | 0.717 | 1.000 |
| language match (en + romanized) | 0.514 | 0.943 |
| retrieval doc recall | 0.579 | 0.954 |
| lead name (corrected labels) | P 1.0 / R 1.0 (0 wrong) | P 1.0 / R 1.0 (0 wrong) |
| lead phone (corrected labels) | P 0.875 / R 1.0 (0 wrong) | P 1.0 / R 1.0 (0 wrong) |
| lead preferred_branch (corrected labels) | P 1.0 / R 1.0 (0 wrong) | P 1.0 / R 1.0 (0 wrong) |
| lead name (original labels) | P 1.0 / R 1.0 (0 wrong) | P 1.0 / R 1.0 (0 wrong) |
| lead phone (original labels) | P 0.875 / R 0.875 (0 wrong) | P 1.0 / R 0.875 (0 wrong) |
| lead preferred_branch (original labels) | P 1.0 / R 1.0 (0 wrong) | P 1.0 / R 1.0 (0 wrong) |
| correct refusals (original labels) | 0.538 | 0.923 |

## Per step (corrected-label run; tokens are totals over the run)

**baseline**

| step | calls/msg | prompt tok | cached | completion tok | reasoning tok | cost USD | mean ms/msg |
|---|---|---|---|---|---|---|---|
| extract | 1.0 | 9,252 | 0 | 6,893 | 5,278 | 0.005524 | 1467.56 |
| reply | 1.0 | 66,535 | 256 | 28,779 | 10,080 | 0.027228 | 1655.44 |
| detect_language | 1.0 | 6,554 | 0 | 7,008 | 6,320 | 0.005188 | 1350.46 |
| shorten | 0.917 | 22,816 | 0 | 64,319 | 58,238 | 0.042014 | 2975.61 |
| translate | 0.667 | 16,203 | 0 | 32,296 | 19,194 | 0.021808 | 1478.63 |

**new**

| step | calls/msg | prompt tok | cached | completion tok | reasoning tok | cost USD | mean ms/msg |
|---|---|---|---|---|---|---|---|
| extract_lead | 0.0 | 0 | 0 | 0 | 0 | 0.000000 | 0.14 |
| route | 0.0 | 0 | 0 | 0 | 0 | 0.000000 | 0.23 |
| retrieve | 0.0 | 0 | 0 | 0 | 0 | 0.000000 | 3.06 |
| validate | 0.0 | 0 | 0 | 0 | 0 | 0.000000 | 2.27 |
| reply | 0.9 | 78,773 | 7,424 | 4,950 | 1,757 | 0.014229 | 1296.65 |
| reply_retry | 0.033 | 3,551 | 512 | 287 | 116 | 0.000666 | 39.1 |

## By language mode (corrected labels)

| engine | mode | n | script | language | answered+grounded | correct refusal | doc recall |
|---|---|---|---|---|---|---|---|
| baseline | en | 20 | 0.90 | 0.90 | 0.47 | 0.75 | 0.88 |
| baseline | ne_deva | 20 | 1.00 | n/a | 0.42 | 0.50 | 0.25 |
| baseline | ne_latin | 15 | 0.00 | 0.00 | 0.70 | 0.33 | 0.60 |
| baseline | mixed | 5 | 1.00 | n/a | 0.33 | 1.00 | 0.33 |
| new | en | 20 | 1.00 | 1.00 | 1.00 | 1.00 | 0.91 |
| new | ne_deva | 20 | 1.00 | n/a | 1.00 | 0.83 | 1.00 |
| new | ne_latin | 15 | 1.00 | 0.87 | 1.00 | 1.00 | 1.00 |
| new | mixed | 5 | 1.00 | n/a | 0.67 | 1.00 | 0.83 |

## Failures (corrected labels)

**baseline**: ungrounded: [('c008', ['You can cancel auto-renewal with 7-day notice.', 'The branches are Thamel, Baluwatar, and Jhamsikhel.']), ('c009', ['Payments clear in a few hours, up to 24 hours.', 'If the membership is still inactive after the clearing time, the customer can bring a receipt and ID to any branch.', 'If the membership is still inactive after the clearing time, the customer can call the business.', 'If the membership is still inactive after the clearing time, the customer can email a receipt to support@pulsefitness.com.np.']), ('c011', ['Customers can book Spin classes at the desk.']), ('c015', ['The student discount does not apply to branch surcharges.', 'Add-on fees (e.g., All-Branch) are full price.', 'Customers must bring a photo ID when signing up.', 'Customers must bring a health form when signing up.']), ('c016', ['The registration fee is NRs 1,500 per employee unless covered by the employer.', 'The sales team replies within 2 business days.']), ('c019', ['NPR 60,000 is below the price of the 12-month Premium plan at Thamel.', 'Customers must visit the Thamel desk or call with ID to get an exact quote.']), ('c025', ['सौना थमेल, बालुवाटार, झम्सिखेल तीनै शाखामा उपलब्ध छ।', 'झम्सिखेलमा प्रिमियम योजना साथ सौना प्रयोग गर्न अतिरिक्त रु ५००/महिना लाग्छ।']), ('c029', ['फोन 01-555-000, WhatsApp/इमेल, वा काउन्टरबाट बुकिङ गर्न सकिन्छ।', 'बुकिङ पछि पुष्टि सन्देश पाउनुहुनेछ।']), ('c031', ['सामान्य सदस्यता (बेसिक, प्लस, प्रिमियम) मा उमेर प्रतिबन्ध छैन', '१६-वर्ष मुनिका लागि अभिभावकको सहमति आवश्यक पर्न सक्छ', 'सदस्यता लिँदा फोटो-सहितको परिचयपत्र ल्याउनुपर्छ']), ('c033', ['Membership, registration, one-day pass, and locker rental prices are the same across all branches.']), ('c034', ['Pulse Fitness Nepal does not sell protein powder.', 'Pulse Fitness Nepal does not sell other supplements.']), ('c035', ['झम्सिखेलमा योग समूह कक्षा १०:००-४:०० भित्र चल्छ।', 'पुरुष/सामान्य कक्षा अन्य समयमा हुन सक्छ।']), ('c038', ['Pulse Fitness Nepal offers group classes such as Aerobics, Zumba, HIIT, and Yoga.', 'Boxing classes are not available.']), ('c039', ['Health declaration form is required for the gym.', 'Photo ID is required for the gym.', 'There is an exception for pregnant women regarding the age limit or trial rules.', "Doctor's advice is mandatory before exercising."]), ('c045', ['A health form is required for the student discount.']), ('c047', ['eSewa is accepted at Thamel, Baluwatar, and Jhamsikhel branches.']), ('c053', ['A sauna add-on is available for an additional fee.']), ('c054', ['Free Wi-Fi is available to members at the gym.', 'The Wi-Fi password can be obtained at the front counter of each branch.', 'The Wi-Fi password can be obtained via the member portal or app.', 'The same process for obtaining the Wi-Fi password applies at Thamel, Baluwatar, and Jhamsikhel branches.', 'New members can log in to the portal after membership to view the password.']), ('c056', ['Group classes include Zumba, Yoga, and HIIT'])]; missed_refusals: ['c009', 'c024', 'c032', 'c033', 'c054', 'c055']; false_refusals: ['c059']; not_answering: ['c001', 'c002', 'c007', 'c035', 'c039']; script_mismatch: ['c001', 'c007', 'c041', 'c042', 'c043', 'c044', 'c045', 'c046', 'c047', 'c048', 'c049', 'c050', 'c051', 'c052', 'c053', 'c054', 'c055']; language_mismatch: ['c001', 'c007', 'c041', 'c042', 'c043', 'c044', 'c045', 'c046', 'c047', 'c048', 'c049', 'c050', 'c051', 'c052', 'c053', 'c054', 'c055']

**new**: ungrounded: [('c033', ['There are no special discounts or festival offers for Dashain.'])]; missed_refusals: ['c033']; false_refusals: ['c056']; language_mismatch: ['c041', 'c042']

Judge (qwen/qwen3.8-27b) calls billed in this scoring run: 0 (0 tokens); cached verdicts are free. Outside the per-message budget.
