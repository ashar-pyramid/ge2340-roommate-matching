// GE2340 survey fixes, part 2.
// Part 1 (backup, Student ID removal, consent, Section 1) already ran on 17 Nov 2026.
// Paste into the form's Apps Script editor (replacing the old code) and run finishFixes once.
// It stops without changing anything if the form already has responses.

const FORM_ID = '1J2uoFPMCTSBcMyDMISKTSjw07PSxLAgL1pzSYlN5mWU';

const AGREE_LOW = 'Strongly disagree';
const AGREE_HIGH = 'Strongly agree';

const PROFILES = {
  'Profile A:': 'Profile A: Goes to bed before 11 PM and wakes up before 7 AM. A tidy room is very important to them and they clean every day. Needs silence to study and never hosts study groups. Rarely has guests and dislikes noise in the evening. Likes the room cool with the AC on.',
  'Profile B:': 'Profile B: Goes to bed after 2 AM and wakes up after 10 AM. Not bothered by mess and rarely cleans. Does not need silence to study and sometimes hosts study groups. Often has friends over and is comfortable with music and gaming in the evening. Prefers a moderate temperature.',
  'Profile C:': 'Profile C: Goes to bed between 12 and 1 AM and wakes up between 8 and 9 AM. Fairly tidy and cleans about once a week. Prefers quiet when studying but does not need silence, and occasionally hosts a study group. Sometimes has guests and is fine with some evening noise. Prefers a moderate temperature.',
  'Profile D:': 'Profile D: Goes to bed between 11 PM and midnight and wakes up between 7 and 8 AM. Relaxed about tidiness and cleans every few weeks. Does not mind background noise when studying and often hosts study groups. Often has friends over and is comfortable with evening noise. Likes a warm room with minimal AC.',
  'Profile E:': 'Profile E: Goes to bed between 1 and 2 AM and wakes up between 9 and 10 AM. Keeps the room spotless and cleans every day. Needs silence to study and never hosts study groups. Rarely has guests and dislikes evening noise. Likes the room cool with the AC on.',
};

function finishFixes() {
  const form = FormApp.openById(FORM_ID);

  const n = form.getResponses().length;
  if (n > 0) {
    throw new Error('This form already has ' + n + ' response(s). Stopping so no answers are lost. Nothing was changed.');
  }

  form.setTitle(form.getTitle().trim());

  // Fix 4 first: the old free-text title contains words like "sleep schedules"
  // that would confuse the searches below, so rename it before anything else.
  find(form, 'describe your ideal roommate')
    .setTitle('Describe yourself as a roommate (optional)')
    .setHelpText('In a few sentences, describe your living habits and anything a roommate should know that the questions above did not cover. Please do not include your name, student ID or contact details.');
  find(form, 'section 3: optional free text')
    .setTitle('Section 3: About You as a Roommate (Optional)')
    .setHelpText('This section is optional.');

  // Section 2 headings without the restarting numbers.
  find(form, 'sleep schedule:').setTitle('Sleep Schedule');
  find(form, 'cleanliness & tidiness').setTitle('Cleanliness & Tidiness');
  find(form, 'study habits in room').setTitle('Study Habits in Room');
  find(form, 'socializing & noise').setTitle('Socializing & Noise');
  find(form, 'air conditioning & temperature').setTitle('Air Conditioning & Temperature');

  // Fix 6: bedtime with 5 choices.
  find(form, 'go to bed on weekdays').asMultipleChoiceItem()
    .setTitle('What time do you usually go to bed on weekdays?')
    .setChoiceValues(['Before 11:00 PM', '11:00 PM – 12:00 AM', '12:00 – 1:00 AM', '1:00 – 2:00 AM', 'After 2:00 AM']);

  // Fix 5: wake-up time as fixed choices instead of a time picker.
  const wakeOld = find(form, 'wake up on weekdays');
  const wakeNew = form.addMultipleChoiceItem()
    .setTitle('What time do you usually wake up on weekdays?')
    .setChoiceValues(['Before 7:00 AM', '7:00 – 8:00 AM', '8:00 – 9:00 AM', '9:00 – 10:00 AM', 'After 10:00 AM'])
    .setRequired(true);
  replace(form, wakeOld, wakeNew);

  // Fix 7: star ratings become labelled linear scales.
  const spotlessOld = find(form, 'spotless and clutter-free');
  replace(form, spotlessOld,
    addScale(form, 'How important is a spotless and clutter-free room to you?', 'Not important', 'Very important'));
  const silenceOld = find(form, 'studying in absolute silence');
  replace(form, silenceOld,
    addScale(form, 'I prefer studying in absolute silence inside the dorm room.', AGREE_LOW, AGREE_HIGH));
  const groupsOld = find(form, 'host study groups or peers');
  const groups = addScale(form, 'I frequently host study groups or peers in my room.', AGREE_LOW, AGREE_HIGH);
  replace(form, groupsOld, groups);

  // Fix 8: cleaning labels.
  const cleaning = find(form, 'how often do you clean');
  cleaning.setTitle('How often do you clean your living space?');
  cleaning.asScaleItem().setLabels('Rarely', 'Every day');

  // Fix 9: hide the consistency checks among the other questions.
  const check1 = find(form, 'consistency check 1');
  check1.setTitle('To show you are reading carefully, please select "Strongly Agree" for this question.');
  placeAfter(form, check1, groups);
  const check2Old = find(form, 'consistency check 2');
  const check2New = addScale(form, 'A messy or cluttered room does not bother me.', AGREE_LOW, AGREE_HIGH);
  placeAfter(form, check2New, cleaning);
  form.deleteItem(check2Old);
  form.deleteItem(find(form, 'section 4: consistency-check'));

  // Fix 2: noise labels.
  const noise = find(form, 'comfortable with noise');
  noise.setTitle('I am comfortable with noise (music, talking, gaming) during evening hours.');
  noise.asScaleItem().setLabels(AGREE_LOW, AGREE_HIGH);

  find(form, 'expect to have guests').setTitle('How frequently do you expect to have guests or friends over in the room?');
  find(form, 'room temperature to be').setTitle('I prefer the room temperature to be:');

  // Fix 3: rating section and the 5 profiles.
  find(form, 'section 5: hypothetical profile')
    .setTitle('Section 4: Rate These Roommates')
    .setHelpText('Please rate how compatible you would be with each of these 5 made-up students, from 1 (very incompatible) to 5 (very compatible). Assume each student is the same gender as you.');
  Object.keys(PROFILES).forEach(function (key) {
    find(form, key).setTitle(PROFILES[key]);
  });

  // Settings: no email collection, no forced sign-in.
  try {
    form.setEmailCollectionType(FormApp.EmailCollectionType.DO_NOT_COLLECT);
  } catch (e) {
    try { form.setCollectEmail(false); } catch (e2) { Logger.log('Could not change the email setting. Check it by hand.'); }
  }
  form.setLimitOneResponsePerUser(false);

  Logger.log('All fixes applied. Open the form in Preview and check every page.');
}

function norm(s) {
  return String(s || '').replace(/\s+/g, ' ').trim().toLowerCase();
}

// Finds exactly one item whose title contains the text, or stops with an error.
function find(form, text) {
  const t = norm(text);
  const matches = form.getItems().filter(function (i) { return norm(i.getTitle()).indexOf(t) !== -1; });
  if (matches.length !== 1) {
    throw new Error('Expected 1 question containing "' + text + '" but found ' + matches.length + '.');
  }
  return matches[0];
}

function addScale(form, title, low, high) {
  return form.addScaleItem().setTitle(title).setBounds(1, 5).setLabels(low, high).setRequired(true);
}

// Puts newItem where oldItem was, then deletes oldItem.
function replace(form, oldItem, newItem) {
  form.moveItem(newItem.getIndex(), oldItem.getIndex());
  form.deleteItem(oldItem);
}

function placeAfter(form, item, anchor) {
  const from = item.getIndex();
  const a = anchor.getIndex();
  form.moveItem(from, from > a ? a + 1 : a);
}
