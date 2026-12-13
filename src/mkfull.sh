#!/bin/bash
set -e
cd ${KIT_WIN}/fw/out
grep -v -F -f <(awk '{print $2" "$3}' manifest_pilot.txt) manifest_all.txt > m_rest.txt
split -n l/3 -d m_rest.txt mchunk_
for i in 0 1 2; do mv mchunk_0$i manifest_full$i.txt; awk '{print $2" "$3}' manifest_full$i.txt > tasks_full$i.txt; done
wc -l manifest_full*.txt
